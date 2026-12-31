# Where it is going

Open models are moving to large sparse MoE "flash" models: hundreds of
billions of parameters, about 10–20B active a token, a new release every few
weeks. memdoorllm's aim is to run them for a team on one machine.

| Next | Why |
|---|---|
| Flash models on one GPU, with lookup tables and cold experts in host RAM | a few sessions read few experts a step, so RAM holds the rest at little cost |
| One model across several GPUs in one machine ([#448](https://github.com/guregodevo/memdoorllm/issues/448)) | the same models at 4-bit for many sessions |
| A new model on the day it ships ([#447](https://github.com/guregodevo/memdoorllm/issues/447)) | one GGUF in, an engine for this GPU out |
| Many short requests at once | close the gap with vLLM |
