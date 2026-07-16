# Experiment Dashboard — 远程打开（同 codegen_cgh）

## 方法（SSH 隧道）

### 1. 远程机器

```bash
cd /root/siton-tmp/assignment_A
bash comp/serve.sh
```

默认监听 **8082**（8080 给 codegen，8081 给 sft_cgh2）。

### 2. 本机 PowerShell

```powershell
ssh -N -L 8083:localhost:8082 root@ubuntu-root
```

含义：本机 `8083` → 远程 `8082`。

### 3. 浏览器

```
http://localhost:8083/comp/
```

## 与 codegen 对照

| 项目 | 远程启动 | PowerShell 隧道 | 浏览器 |
|------|----------|-----------------|--------|
| codegen | `GPU_ID=0 bash codegen_cgh/scripts/serve.sh` | `ssh -N -L 8082:localhost:8080 root@ubuntu-root` | `http://localhost:8082/codegen_cgh/frontend/` |
| comp | `bash comp/serve.sh` | `ssh -N -L 8083:localhost:8082 root@ubuntu-root` | `http://localhost:8083/comp/` |

两个可以同时开：本地用 **8082** 看 codegen，用 **8083** 看 comp。
