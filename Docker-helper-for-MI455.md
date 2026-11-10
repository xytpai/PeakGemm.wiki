```bash
#!/usr/bin/env bash

docker run \
    -itd \
    --privileged \
    --group-add video \
    --network=host \
    --ipc=host \
    --security-opt seccomp=unconfined \
    --device=/dev/kfd \
    --device=/dev/dri \
    -v /home/xiaobizh/xyt:/home/yuxu \
    -v /data2/models:/models:ro \
    --name xyt_docker \
    --entrypoint /bin/bash \
    rocm/fw-bringup-mlperf:gfx1250-atom-20261106

# ln -s libamdhip64.so.7 \
#   /usr/local/lib/python3.12/dist-packages/_rocm_sdk_core/lib/libamdhip64.so
```

```bash
docker exec -it --privileged xyt_docker /bin/bash
docker stop xyt_docker ; docker rm xyt_docker
```
