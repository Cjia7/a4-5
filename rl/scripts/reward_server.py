#!/usr/bin/env python3
"""代码任务 HTTP 奖励服务，供 PPO / GRPO 等 RL 训练调用。

请求示例（POST /v1/reward）:
  {"model": "model", "messages": ["<prompt+completion 解码文本>", ...]}

响应示例:
  {"scores": [0.42, 0.87, ...]}

每条 message 应包含模型完整输出，并在末尾附带隐藏标记 [RL_TASK_ID:xxx]，
服务端据此查 code_rl_meta.json 并执行单元测试打分。
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


# 项目根目录（assignment_A），保证能 import rl.reward.code_reward
ASSIGNMENT_ROOT = Path(__file__).resolve().parents[2]
if str(ASSIGNMENT_ROOT) not in sys.path:
    sys.path.insert(0, str(ASSIGNMENT_ROOT))

from rl.reward.code_reward import CodeRewardConfig, CodeRewardEvaluator, TaskMetaStore, score_message

# 默认配置：元数据路径、监听地址与端口
DEFAULT_META = ASSIGNMENT_ROOT / "rl" / "data" / "code_rl_meta.json"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765

logger = logging.getLogger("code_reward_server")


class RewardState:
    """服务运行时状态：元数据索引 + 打分器，启动时加载一次，供所有请求复用。"""

    def __init__(self, meta_path: Path, config: CodeRewardConfig, verbose: bool = False) -> None:
        # 按 task_id 索引题目元数据（tests、reference_code 等）
        self.meta_store = TaskMetaStore(meta_path)
        # 代码奖励评估器（格式/语法/函数名/单元测试）
        self.evaluator = CodeRewardEvaluator(config)
        self.verbose = verbose

    def score_batch(self, messages: list[str]) -> list[float]:
        """对一批 message 逐条打分，返回与输入等长的 reward 列表。"""
        scores: list[float] = []
        for message in messages:
            # 核心打分逻辑在 code_reward.score_message 中
            breakdown = score_message(message, self.meta_store, self.evaluator)
            scores.append(float(breakdown.total))
            if self.verbose:
                task_id = TaskMetaStore.extract_task_id(message)
                logger.info(
                    "task=%s total=%.4f format=%s syntax=%s func=%s tests=%s/%s",
                    task_id,
                    breakdown.total,
                    breakdown.format_ok,
                    breakdown.syntax_ok,
                    breakdown.func_name_ok,
                    breakdown.passed_tests,
                    breakdown.total_tests,
                )
        return scores


# 全局服务状态；RewardHandler 通过此变量访问 meta_store 和 evaluator
STATE: RewardState | None = None


class RewardHandler(BaseHTTPRequestHandler):
    """HTTP 请求处理器：健康检查（GET）与打分接口（POST）。
    ThreadingHTTPServer 会为每个请求创建一个线程，并实例化一个 RewardHandler 来处理该请求
    """

    server_version = "CodeRewardServer/1.0"

    def log_message(self, format: str, *args: Any) -> None:
        """将 HTTP 访问日志重定向到 Python logger，而非默认 stderr。"""
        logger.info("%s - %s", self.address_string(), format % args)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        """统一 JSON 响应：设置状态码、Content-Type 并写入 body。"""
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        """健康检查接口，供 start_reward_server.sh 和训练脚本判断服务是否就绪。"""
        if self.path in {"/", "/health", "/v1/health"}:
            assert STATE is not None
            self._send_json(
                200,
                {
                    "status": "ok",
                    "tasks": len(STATE.meta_store.by_task_id),  # 已加载的题目数量
                    "metadata_path": str(STATE.meta_store.meta_path),
                },
            )
            return
        self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        """核心打分接口：接收 messages 列表，返回 scores 列表。
        客户端 POST
        │
        ▼
    路径是否允许？ ──否──► 404
        │是
        ▼
     按 Content-Length 读 body（空则用 b"{}"）
        │
        ▼
     JSON 是否合法？ ──否──► 400 invalid json
        │是
        ▼
     messages 是否为 list？ ──否──► 400
        │是
        ▼
      断言 STATE，score_batch 打分
        │
        ▼
     200 {"scores": [...]}
        
        """
        if self.path not in {"/v1/reward", "/reward"}:
            self._send_json(404, {"error": "not found"})
            return

        # 读取请求 body
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            self._send_json(400, {"error": "invalid json"})
            return

        messages = payload.get("messages")
        if not isinstance(messages, list):
            self._send_json(400, {"error": "messages must be a list"})
            return

        assert STATE is not None
        scores = STATE.score_batch([str(item) for item in messages])
        self._send_json(200, {"scores": scores})


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="Code-task reward server for PPO")
    parser.add_argument("--host", default=DEFAULT_HOST, help="监听地址")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="监听端口")
    parser.add_argument("--meta_path", type=Path, default=DEFAULT_META, help="题目元数据 JSON 路径")
    parser.add_argument("--test_timeout", type=float, default=5.0, help="单条 assert 超时（秒）")
    parser.add_argument("--memory_mb", type=int, default=1024, help="测试子进程内存上限（MB）")
    parser.add_argument("--verbose", action="store_true", help="打印每条打分的详细日志")
    return parser.parse_args()


def main() -> None:
    """启动 HTTP 奖励服务。"""
    args = parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")

    global STATE
    config = CodeRewardConfig(test_timeout=args.test_timeout, memory_mb=args.memory_mb)
    STATE = RewardState(args.meta_path.resolve(), config, verbose=args.verbose)

    # ThreadingHTTPServer：每个请求独立线程，避免单条测试阻塞整个服务
    server = ThreadingHTTPServer((args.host, args.port), RewardHandler)
    logger.warning("Code reward server listening on http://%s:%s (meta=%s)", args.host, args.port, args.meta_path)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.warning("Shutting down reward server")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
