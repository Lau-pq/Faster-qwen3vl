FROM public.ecr.aws/docker/library/python@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
RUN useradd --uid 2000 --create-home agent \
 && useradd --uid 2001 --create-home grader \
 && mkdir -p /submission /opt/candidate-env /opt/researchboost/ws/targets /run/researchboost \
 && chmod 0711 /run/researchboost
COPY workspace/ /opt/researchboost/ws/
COPY reference/ /opt/researchboost/ws/targets/reference/
COPY bootstrap.py entrypoint.sh no_credentials.py /opt/researchboost/
RUN cp -a /opt/researchboost/ws/targets/reference /submission/qwen3vl_allava \
 && printf '%s\n' '{"environment":{}}' > /submission/switches.json \
 && chmod -R a+rX /opt/researchboost \
 && chmod -R a+rX,u+w /submission/qwen3vl_allava \
 && chown -R agent:agent /submission/qwen3vl_allava /submission/switches.json /opt/candidate-env
WORKDIR /submission/qwen3vl_allava
ENTRYPOINT ["/bin/sh", "/opt/researchboost/entrypoint.sh"]
CMD ["sleep", "infinity"]
