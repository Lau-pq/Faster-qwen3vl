"""Trainer with a lean single-GPU loop driving the hand-scheduled Qwen3-VL step.

The loop follows transformers.Trainer._inner_training_loop step for step (same data order, same
callbacks and logging, same LR schedule, gradient clipping, AdamW) but:
  * the model is not wrapped in DistributedDataParallel (world size 1: the all-reduce is an identity);
  * batches stay in pinned host memory and are copied asynchronously by the step;
  * no host synchronisation per micro-batch (the NaN/Inf logging filter is evaluated on device);
  * clipping + AdamW run as two fused passes over flat parameter/gradient/state buffers.
"""
import gc
import math
import time
from functools import partial

import torch
from torch.utils.data import DataLoader
from transformers import Trainer
from transformers.trainer_callback import ExportableState, TrainerState
from transformers.trainer_utils import TrainOutput, seed_worker, speed_metrics

import trainer as qwen_trainer_patches
from fast_cuda import Kernels
from fast_model import FastQwen3VL


class FlatAdamW(torch.optim.AdamW):
    """torch.optim.AdamW whose state lives in flat BF16 buffers parallel to the flat parameter buffer.

    Same hyper-parameters, param groups and per-parameter state entries (step / exp_avg / exp_avg_sq,
    same dtypes) as torch.optim.AdamW; the update uses FP32 arithmetic in one fused pass."""

    def __init__(self, params, engine=None, **kwargs):
        super().__init__(params, **kwargs)
        self.engine = engine
        self._flat = None

    def _init_flat(self):
        eng = self.engine
        self.flat_m = torch.zeros_like(eng.flat_p)
        self.flat_v = torch.zeros_like(eng.flat_p)
        covered = 0
        self._steps = []
        for group in self.param_groups:
            for p in group["params"]:
                o = eng._off[id(p)]
                n = p.numel()
                st = self.state[p]
                st["step"] = torch.tensor(0.0, dtype=torch.float32)
                st["exp_avg"] = self.flat_m[o:o + n].view_as(p)
                st["exp_avg_sq"] = self.flat_v[o:o + n].view_as(p)
                self._steps.append(st["step"])
                covered += 1
        if covered != len(eng.params):
            raise RuntimeError("FlatAdamW expects every model parameter to be optimised")
        self._flat = True

    def _hyper(self, g):
        return (g["lr"], tuple(g["betas"]), g["eps"], g["weight_decay"], g["amsgrad"], g["maximize"])

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise RuntimeError("closure is not supported")
        if self._flat is None:
            self._init_flat()
        for g in self.param_groups:
            if g["amsgrad"] or g["maximize"]:
                raise RuntimeError("amsgrad/maximize are not supported")
        torch._foreach_add_(self._steps, 1.0)
        step = self._steps[0].item()
        eng = self.engine
        K = Kernels.get()
        st = torch.cuda.current_stream().cuda_stream
        P, G, M, V = eng.flat_p.data_ptr(), eng.flat_g.data_ptr(), self.flat_m.data_ptr(), self.flat_v.data_ptr()

        def hyper(g):
            # scalars are taken now: the language-model part of the update may be issued after the
            # scheduler has already moved the group's learning rate on
            lr = g["lr"].item() if torch.is_tensor(g["lr"]) else g["lr"]
            beta1, beta2 = g["betas"]
            bc1 = 1.0 - beta1 ** step
            bc2 = 1.0 - beta2 ** step
            return (float(lr), float(beta1), float(beta2), float(g["eps"]), float(g["weight_decay"]),
                    float(lr / bc1), float(math.sqrt(bc2)))

        def launch(h, off, n8, grid=None, stream=st):
            b = 2 * off
            if grid is None:
                grid = min(eng.n_sm * 8, (n8 + 255) // 256)
            K.adamw_flat(grid, 256, stream, P + b, G + b, M + b, V + b, n8, eng.coef.data_ptr(), *h)
        split = (eng.region_vis_b[1] + 7) // 8 * 8   # norms + vision tower first, language model second
        if len({self._hyper(g) for g in self.param_groups}) == 1:
            h0 = hyper(self.param_groups[0])
            vstarts = getattr(eng, "vis_chunk_starts", None)
            if vstarts and getattr(eng, "defer_llm_update", False):
                # norms + vision tower block by block (the next window's first vision forward pass follows)
                vb = [0] + list(vstarts) + [split]
                vis_events = []
                for a, b_ in zip(vb[:-1], vb[1:]):
                    n8 = (b_ - a) // 8
                    launch(h0, a, n8, grid=(n8 + 255) // 256)
                    e = torch.cuda.Event()
                    e.record()
                    vis_events.append(e)
                eng.vision_chunks_ready = vis_events
                ev = vis_events[-1]
            else:
                launch(h0, 0, split // 8)
                ev = torch.cuda.Event()
                ev.record()
            # language-model parameters in forward order (embedding, then one chunk per decoder layer), with
            # one short CTA per 8x256 elements so that the next window's first forward pass (high-priority
            # stream, waiting on these per-chunk events) interleaves with the update
            starts = getattr(eng, "llm_wchunks", None) or [eng.norm_ranges[k][0] for k in range(2, len(eng.norm_ranges))]
            bounds = [split] + list(starts) + [eng.flat_p.numel()]
            caller = torch.cuda.current_stream()

            def llm_part():
                layer_events = []
                with torch.cuda.stream(caller):
                    for a, b_ in zip(bounds[:-1], bounds[1:]):
                        n8 = (b_ - a) // 8
                        launch(h0, a, n8, grid=(n8 + 255) // 256, stream=caller.cuda_stream)
                        e = torch.cuda.Event()
                        e.record(caller)
                        layer_events.append(e)
                    eng.coef[1:].fill_(1.0)
                eng.llm_params_ready = layer_events      # [embedding (+ boundary), then per layer: q/k/v, o, gate/up, down]
            eng.vision_params_ready = ev
            if getattr(eng, "defer_llm_update", False):
                # issued by the engine once the next window's first vision forward pass is queued (it
                # would otherwise compete with this memory-bound sweep for DRAM bandwidth)
                eng.pending_llm_update = llm_part
            else:
                llm_part()
            return None
        else:
            ev = None
            eng.llm_params_ready = None
            for g in self.param_groups:
                for p in g["params"]:
                    o = eng._off[id(p)]
                    launch(hyper(g), o, (p.numel() + 7) // 8)    # params start 64-element aligned; padding is zero
        eng.coef[1:].fill_(1.0)
        # lets the next window start its vision tower while the language-model parameters are updated
        eng.vision_params_ready = ev
        return None


class FastTrainer(Trainer):
    engine = None

    # ------------------------------------------------------------------ engine / optimizer
    def _ensure_engine(self):
        if self.engine is None:
            self.engine = FastQwen3VL(self.model)
            eng = self.engine
            eng.n_sm = torch.cuda.get_device_properties(eng.dev).multi_processor_count
            eng.coef = torch.tensor([0.0, 1.0], dtype=torch.float32, device=eng.dev)
            self._n_params_flos = None
        return self.engine

    def create_optimizer(self):
        if self.optimizer is None:
            eng = self._ensure_engine()
            # Build the parameter groups exactly as the (patched) upstream create_optimizer does.
            qwen_trainer_patches.create_optimizer(self)
            reference = self.optimizer
            optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args)
            if optimizer_cls is not torch.optim.AdamW or optimizer_kwargs.get("fused") or optimizer_kwargs.get("foreach"):
                return self.optimizer
            groups = []
            for g in reference.param_groups:
                d = {k: v for k, v in g.items() if k not in reference.defaults or k in ("lr", "weight_decay")}
                d["params"] = list(g["params"])
                groups.append(d)
            self.optimizer = FlatAdamW(groups, engine=eng, **optimizer_kwargs)
        return self.optimizer

    def clip_grad_norm(self, max_norm):
        eng = self.engine
        st = torch.cuda.current_stream().cuda_stream
        parts = eng.finish_norm_parts(st)
        Kernels.get().norm_final(1, 1024, st, parts.data_ptr(), parts.numel(), float(max_norm), eng.coef.data_ptr())
        return eng.coef[0]

    # ------------------------------------------------------------------ data
    def get_train_dataloader(self):
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")
        dataset = self.train_dataset
        collator = self._get_collator_with_removed_columns(self.data_collator, description="Training")
        workers = self.args.dataloader_num_workers
        params = {
            "batch_size": self._train_batch_size,
            "collate_fn": collator,
            "num_workers": workers,
            "pin_memory": self.args.dataloader_pin_memory,
            "persistent_workers": self.args.dataloader_persistent_workers,
        }
        if not isinstance(dataset, torch.utils.data.IterableDataset):
            params["sampler"] = self._get_train_sampler(dataset)
            params["drop_last"] = self.args.dataloader_drop_last
            # deeper prefetch so that a whole accumulation window is ready when an update starts
            if workers > 0:
                params["prefetch_factor"] = max(self.args.dataloader_prefetch_factor or 2,
                                                4 * max(self.args.gradient_accumulation_steps, 1) // workers + 2)
            params["worker_init_fn"] = partial(seed_worker, num_workers=workers, rank=self.args.process_index)
        # Same sampler / seeding as accelerator.prepare(), but batches are left in (pinned) host memory.
        return self.accelerator.prepare_data_loader(DataLoader(dataset, **params), device_placement=False)

    def floating_point_ops(self, inputs):
        if self._n_params_flos is None:
            self._n_params_flos = self.model.num_parameters(exclude_embeddings=True)
        ids = inputs.get("input_ids")
        return 6 * (ids.numel() if ids is not None else 0) * self._n_params_flos

    # ------------------------------------------------------------------ step
    def training_step(self, model, inputs, num_items_in_batch=None):
        eng = self._ensure_engine()
        gas = self.current_gradient_accumulation_steps
        if eng.supports(inputs):
            return eng.train_microbatch(inputs, gas)
        return self._reference_step(inputs, gas)

    def _reference_step(self, inputs, gas):
        """Upstream path (autograd through the HF modules) for inputs the fast path does not cover."""
        model = self.model
        model.train()
        eng = self.engine
        eng.reattach_grads()
        if getattr(eng, "_ctx", None) is not None:
            eng.skip_microbatch()
        inputs = self._prepare_inputs(inputs)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            outputs = model(**inputs)
        loss = outputs["loss"] if isinstance(outputs, dict) else outputs[0]
        loss = loss / gas
        loss.backward()
        eng.reattach_grads()
        return loss.detach()

    # ------------------------------------------------------------------ logging without host syncs
    def store_flos(self):
        # world size 1: the cross-process sum of a single scalar is the scalar itself (no collective + .item())
        self.state.total_flos += self.current_flos
        self.current_flos = 0

    def _queue_log(self, tr_loss, grad_norm, learning_rate):
        """Logging part of Trainer._maybe_log_save_evaluate.  The loss / grad-norm values are copied to
        pinned host memory behind an event instead of being read with .item() (which would drain the GPU
        queue every update); the log entry is emitted once the values are available."""
        if self.control.should_log and self.state.global_step > self._globalstep_last_logged:
            steps = self.state.global_step - self._globalstep_last_logged
            gn = grad_norm.detach().float().reshape(()) if torch.is_tensor(grad_norm) else None
            dev_vals = torch.stack([tr_loss.detach().float().reshape(()), gn if gn is not None else torch.zeros((), device=tr_loss.device)])
            host = torch.empty(2, dtype=torch.float32, pin_memory=True)
            host.copy_(dev_vals, non_blocking=True)
            event = torch.cuda.Event()
            event.record()
            tr_loss -= tr_loss
            grad_norm_val = grad_norm if (grad_norm is not None and gn is None) else None
            self._pending_logs.append((host, event, steps, gn is not None, grad_norm_val, learning_rate,
                                       self.state.global_step, self.state.epoch))
            self._globalstep_last_logged = self.state.global_step
            self.store_flos()
        if self.control.should_evaluate or self.control.should_save:
            raise RuntimeError("evaluation / checkpointing during training is not supported by the fast trainer")

    def _emit_logs(self, block):
        while self._pending_logs:
            host, event, steps, has_gn, gn_val, lr, step, epoch = self._pending_logs[0]
            if not block and not event.query():
                return
            event.synchronize()
            self._pending_logs.pop(0)
            loss_sum, gnorm = host.tolist()
            logs = {"loss": round(loss_sum / steps, 4)}
            if has_gn:
                logs["grad_norm"] = gnorm
            elif gn_val is not None:
                logs["grad_norm"] = gn_val
            if lr is not None:
                logs["learning_rate"] = lr
            else:
                logs["learning_rate"] = self._get_learning_rate()
            self._total_loss_scalar += loss_sum
            if epoch is not None:
                logs["epoch"] = epoch
            self.state.log_history.append({**logs, "step": step})
            self.control = self.callback_handler.on_log(self.args, self.state, self.control, logs)

    # ------------------------------------------------------------------ loop
    def _inner_training_loop(self, batch_size=None, args=None, resume_from_checkpoint=None, trial=None,
                             ignore_keys_for_eval=None):
        if resume_from_checkpoint is not None:
            raise RuntimeError("resuming is not supported by the fast trainer")
        self.accelerator.free_memory()
        self._train_batch_size = batch_size
        eng = self._ensure_engine()
        train_dataloader = self.get_train_dataloader()
        total_train_batch_size = self.get_total_train_batch_size(args)
        (num_train_epochs, num_update_steps_per_epoch, num_examples, num_train_samples, epoch_based, len_dataloader,
         max_steps) = self.set_initial_training_values(args, train_dataloader, total_train_batch_size)
        num_train_tokens = None
        if self._created_lr_scheduler:
            self.lr_scheduler = None
            self._created_lr_scheduler = False
        self.create_optimizer_and_scheduler(num_training_steps=max_steps)
        self.state = TrainerState(stateful_callbacks=[
            cb for cb in self.callback_handler.callbacks + [self.control] if isinstance(cb, ExportableState)])
        self.state.is_hyper_param_search = trial is not None
        self.state.train_batch_size = self._train_batch_size
        self.state.compute_steps(args, max_steps)
        # Recomputation (gradient checkpointing) is unnecessary: the hand-written backward keeps the
        # activations it needs, which fit comfortably in memory.
        model = self.model
        self.model_wrapped = model
        model.train()
        self.state.epoch = 0
        start_time = time.time()
        epochs_trained = 0
        for attr in ("model", "optimizer", "lr_scheduler"):
            setattr(self.callback_handler, attr, getattr(self, attr))
        self.callback_handler.train_dataloader = train_dataloader
        self.state.init_training_references(self, max_steps, num_train_epochs, trial)
        tr_loss = torch.tensor(0.0, device=args.device)
        self._pending_logs = []
        self._total_loss_scalar = 0.0
        self._globalstep_last_logged = self.state.global_step
        grad_norm = None
        learning_rate = None
        self.control = self.callback_handler.on_train_begin(args, self.state, self.control)
        gas = args.gradient_accumulation_steps
        # The model, dataset annotations, tokenizer etc. are long-lived: move them out of the garbage
        # collector's tracked generations so that periodic full collections (which stall kernel issue for
        # 50-150 ms) only scan objects created during training.
        gc.collect()
        gc.freeze()
        for epoch in range(epochs_trained, num_train_epochs):
            epoch_dataloader = train_dataloader
            if hasattr(epoch_dataloader, "set_epoch"):
                epoch_dataloader.set_epoch(epoch)
            steps_in_epoch = len(epoch_dataloader) if len_dataloader is not None else args.max_steps * gas
            self.control = self.callback_handler.on_epoch_begin(args, self.state, self.control)
            step = -1
            epoch_iterator = iter(epoch_dataloader)
            remainder = steps_in_epoch % gas
            if remainder == 0:
                remainder = gas
            total_updates = steps_in_epoch // gas + int(remainder < gas)
            prefetched = None
            pend_losses = []
            for update_step in range(total_updates):
                num_batches = gas if update_step != (total_updates - 1) else remainder
                if prefetched is not None:
                    batch_samples, prefetched = prefetched, None     # window already begun after the last update
                else:
                    batch_samples = []
                    for _ in range(num_batches):
                        try:
                            batch_samples.append(next(epoch_iterator))
                        except StopIteration:
                            break
                    if batch_samples:
                        eng.begin_update(batch_samples)
                self.current_gradient_accumulation_steps = len(batch_samples)
                for i, inputs in enumerate(batch_samples):
                    step += 1
                    do_sync_step = (step + 1) % gas == 0 or (step + 1) == steps_in_epoch
                    if step % gas == 0:
                        self.control = self.callback_handler.on_step_begin(args, self.state, self.control)
                    eng.loss_ready = True
                    tr_loss_step = self.training_step(model, inputs, None)
                    # a micro-batch's loss may be a placeholder that the engine completes with the next
                    # micro-batch (shared output-embedding pass); losses are accumulated in order once final
                    pend_losses.append(tr_loss_step)
                    if eng.loss_ready:
                        for tl in pend_losses:
                            if args.logging_nan_inf_filter:
                                bad = ~torch.isfinite(tl)
                                tr_loss = torch.where(bad, tr_loss + tr_loss / (1 + self.state.global_step - self._globalstep_last_logged),
                                                      tr_loss + tl)
                            else:
                                tr_loss = tr_loss + tl
                        pend_losses = []
                    self.current_flos += float(self.floating_point_ops(inputs))
                    batch_samples[i] = None
                    if do_sync_step:
                        assert not pend_losses, "loss of a micro-batch still pending at the end of the window"
                        if args.max_grad_norm is not None and args.max_grad_norm > 0:
                            if isinstance(self.optimizer, FlatAdamW):
                                # the clipping factor is applied to the gradients inside the fused update
                                grad_norm = self.clip_grad_norm(args.max_grad_norm)
                            else:
                                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                        self.control = self.callback_handler.on_pre_optimizer_step(args, self.state, self.control)
                        # the language-model part of the update is issued by the engine behind the next
                        # window's first vision forward pass when that window is begun below
                        nxt = update_step + 1
                        eng.defer_llm_update = (isinstance(self.optimizer, FlatAdamW) and nxt < total_updates
                                                and self.state.global_step + 1 < max_steps)
                        self.optimizer.step()
                        eng.defer_llm_update = False
                        self.control = self.callback_handler.on_optimizer_step(args, self.state, self.control)
                        learning_rate = self._get_learning_rate()
                        if not isinstance(self.lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                            self.lr_scheduler.step()
                        self.state.global_step += 1
                        self.state.epoch = epoch + (step + 1) / steps_in_epoch
                        if getattr(eng, "pending_llm_update", None) is not None:
                            nb = gas if nxt != (total_updates - 1) else remainder
                            prefetched = []
                            for _ in range(nb):
                                try:
                                    prefetched.append(next(epoch_iterator))
                                except StopIteration:
                                    break
                            if prefetched:
                                eng.begin_update(prefetched)        # issues the deferred update part
                            else:
                                prefetched = None
                            eng.flush_pending_update()
                        self.control = self.callback_handler.on_step_end(args, self.state, self.control)
                        self._queue_log(tr_loss, grad_norm, learning_rate)
                        self._emit_logs(block=False)
                    else:
                        self.control = self.callback_handler.on_substep_end(args, self.state, self.control)
                    if self.control.should_epoch_stop or self.control.should_training_stop:
                        break
                if self.control.should_epoch_stop or self.control.should_training_stop:
                    break
            if step < 0:
                self.control.should_training_stop = True
            self.control = self.callback_handler.on_epoch_end(args, self.state, self.control)
            self._queue_log(tr_loss, grad_norm, learning_rate)
            if self.control.should_training_stop:
                break
        self._emit_logs(block=True)
        gc.unfreeze()
        self._total_loss_scalar += tr_loss.item()
        effective_global_step = max(self.state.global_step, 0.001)
        train_loss = self._total_loss_scalar / effective_global_step
        metrics = speed_metrics("train", start_time, num_samples=num_train_samples, num_steps=self.state.max_steps,
                                num_tokens=num_train_tokens)
        self.store_flos()
        metrics["total_flos"] = self.state.total_flos
        metrics["train_loss"] = train_loss
        self.is_in_train = False
        self._memory_tracker.stop_and_update_metrics(metrics)
        self.log(metrics)
        self.control = self.callback_handler.on_train_end(args, self.state, self.control)
        self._finish_current_push()
        return TrainOutput(self.state.global_step, train_loss, metrics)
