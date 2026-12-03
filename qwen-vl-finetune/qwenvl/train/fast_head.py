"""Selected-row LM head and loss with the reference BF16 gradient geometry."""
import ctypes
from ctypes import c_int64, c_void_p

import torch
import torch.nn.functional as F

from fast_opt import _compile

from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLCausalLMOutputWithPast,
    Qwen3VLForConditionalGeneration,
)


_BACKWARD_SOURCE = r"""
#include <cuda_bf16.h>

union Float8 {
  float4 v[2];
  float f[8];
};

union BF16x8 {
  uint4 v;
  __nv_bfloat16 h[8];
};

extern "C" __global__ void head_backward(
    const float *__restrict__ log_probs,
    const long long *__restrict__ labels,
    const long long *__restrict__ positions,
    __nv_bfloat16 *__restrict__ grad_rows,
    const float *__restrict__ grad_loss,
    long long rows,
    long long vocab) {
  long long groups = rows * vocab / 8;
  for (long long group = (long long)blockIdx.x * blockDim.x + threadIdx.x;
       group < groups;
       group += (long long)gridDim.x * blockDim.x) {
    long long base = group * 8;
    long long row = base / vocab;
    long long column = base - row * vocab;
    Float8 input;
    input.v[0] = *reinterpret_cast<const float4 *>(log_probs + base);
    input.v[1] = *reinterpret_cast<const float4 *>(log_probs + base + 4);
    BF16x8 output;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float value = expf(input.f[i]);
      if (column + i == labels[row]) value = __fsub_rn(value, 1.0f);
      value = __fmul_rn(value, *grad_loss);
      value = __fmul_rn(value, 1.0f / (float)rows);
      output.h[i] = __float2bfloat16_rn(value);
    }
    *reinterpret_cast<uint4 *>(
        grad_rows + positions[row] * vocab + column) = output.v;
  }
}
"""


class _HeadBackward:
    def __init__(self):
        self.cu, self.function, self.module = _compile(_BACKWARD_SOURCE, "head_backward")

    def launch(self, log_probs, labels, positions, grad_rows, grad_loss):
        rows, vocab = log_probs.shape
        groups = rows * vocab // 8
        grid = min((groups + 255) // 256, 65535)
        storage = [
            c_void_p(log_probs.data_ptr()),
            c_void_p(labels.data_ptr()),
            c_void_p(positions.data_ptr()),
            c_void_p(grad_rows.data_ptr()),
            c_void_p(grad_loss.data_ptr()),
            c_int64(rows),
            c_int64(vocab),
        ]
        pointers = (c_void_p * len(storage))(
            *(c_void_p(ctypes.addressof(value)) for value in storage)
        )
        stream = c_void_p(torch.cuda.current_stream().cuda_stream)
        status = self.cu.cuLaunchKernel(
            self.function, grid, 1, 1, 256, 1, 1, 0, stream, pointers, None
        )
        if status:
            raise RuntimeError(f"Head backward launch failed: {status}")


_HEAD_BACKWARD = None


class _SelectedLMHeadLoss(torch.autograd.Function):
    _grad_rows = None
    _previous_positions = None
    _logits = None
    _log_probs = None

    @staticmethod
    def forward(ctx, hidden_states, weight, shift_labels, positions):
        hidden_size = hidden_states.shape[-1]
        selected_labels = shift_labels.view(-1).index_select(0, positions)
        selected_hidden = hidden_states.reshape(-1, hidden_size).index_select(0, positions)
        rows = selected_hidden.shape[0]
        vocab_size = weight.shape[0]
        logits = _SelectedLMHeadLoss._logits
        if logits is None or logits.shape[0] < rows:
            capacity = (rows + 255) // 256 * 256
            logits = torch.empty(
                (capacity, vocab_size), dtype=torch.bfloat16, device=hidden_states.device
            )
            _SelectedLMHeadLoss._logits = logits
        selected_logits = logits[:rows]
        torch.mm(selected_hidden, weight.t(), out=selected_logits)
        log_probs = _SelectedLMHeadLoss._log_probs
        if log_probs is None or log_probs.shape[0] < rows:
            capacity = (rows + 255) // 256 * 256
            log_probs = torch.empty(
                (capacity, vocab_size), dtype=torch.float32, device=hidden_states.device
            )
            _SelectedLMHeadLoss._log_probs = log_probs
        selected_log_probs = log_probs[:rows]
        selected_log_probs.copy_(selected_logits)
        torch.ops.aten._log_softmax.out(
            selected_log_probs, -1, False, out=selected_log_probs
        )
        loss = F.nll_loss(selected_log_probs, selected_labels, reduction="mean")
        ctx.save_for_backward(
            hidden_states, weight, selected_log_probs, selected_labels, positions
        )
        return loss

    @staticmethod
    def backward(ctx, grad_loss):
        hidden_states, weight, log_probs, selected_labels, positions = ctx.saved_tensors
        hidden_size = hidden_states.shape[-1]
        vocab_size = weight.shape[0]
        grad_rows = _SelectedLMHeadLoss._grad_rows
        if grad_rows is None:
            grad_rows = torch.zeros(
                (2048, vocab_size),
                dtype=torch.bfloat16,
                device=hidden_states.device,
            )
            _SelectedLMHeadLoss._grad_rows = grad_rows
        previous = _SelectedLMHeadLoss._previous_positions
        if previous is not None:
            grad_rows.index_fill_(0, previous, 0.0)
        grad_rows = grad_rows[: hidden_states.shape[1]]
        _SelectedLMHeadLoss._previous_positions = positions
        global _HEAD_BACKWARD
        if _HEAD_BACKWARD is None:
            _HEAD_BACKWARD = _HeadBackward()
        _HEAD_BACKWARD.launch(
            log_probs, selected_labels, positions, grad_rows, grad_loss
        )
        grad_hidden = torch.mm(grad_rows, weight).reshape_as(hidden_states)
        grad_weight = torch.mm(grad_rows.t(), hidden_states.reshape(-1, hidden_size))
        return grad_hidden, grad_weight, None, None


def _selected_head_qwen3vl_forward(
    self,
    input_ids=None,
    attention_mask=None,
    position_ids=None,
    past_key_values=None,
    inputs_embeds=None,
    labels=None,
    pixel_values=None,
    pixel_values_videos=None,
    image_grid_thw=None,
    video_grid_thw=None,
    cache_position=None,
    logits_to_keep=0,
    **kwargs,
):
    outputs = self.model(
        input_ids=input_ids,
        pixel_values=pixel_values,
        pixel_values_videos=pixel_values_videos,
        image_grid_thw=image_grid_thw,
        video_grid_thw=video_grid_thw,
        position_ids=position_ids,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        cache_position=cache_position,
        **kwargs,
    )
    hidden_states = outputs[0]
    if labels is not None and logits_to_keep == 0 and self.lm_head.bias is None:
        shift_labels = F.pad(labels, (0, 1), value=-100)[..., 1:].contiguous()
        positions = shift_labels.view(-1).ne(-100).nonzero(as_tuple=False).squeeze(1)
        loss = _SelectedLMHeadLoss.apply(
            hidden_states, self.lm_head.weight, shift_labels, positions
        )
        logits = None
    else:
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])
        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.text_config.vocab_size,
            )
    return Qwen3VLCausalLMOutputWithPast(
        loss=loss,
        logits=logits,
        past_key_values=outputs.past_key_values,
        rope_deltas=outputs.rope_deltas,
    )


Qwen3VLForConditionalGeneration.forward = _selected_head_qwen3vl_forward
