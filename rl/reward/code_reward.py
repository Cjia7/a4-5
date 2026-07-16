"""可执行代码任务的奖励函数，供 RL 对齐训练（PPO / RLOO 等 API 式 reward server）使用。

默认加权奖励信号（总分约 1.0）：
  - format:      输出是否符合代码格式约定
  - syntax:      生成代码能否通过 ast.parse 语法检查
  - func_name:   是否定义了期望的函数名
  - tests:       MBPP 风格单元测试的通过率
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


# 匹配 Markdown 围栏代码块，例如 ```python ... ``` 或 ``` ... ```
# (?:python|py)? 表示语言标记可选；(.*?) 非贪婪捕获代码内容；DOTALL 让 . 匹配换行
FENCED_CODE_RE = re.compile(r"```(?:python|py)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
# 从训练消息末尾提取隐藏的任务 ID，例如 [RL_TASK_ID:746] -> "746"
TASK_ID_RE = re.compile(r"\[RL_TASK_ID:(\d+)\]")
# 提取 def 定义的函数名，例如 def foo(x): -> "foo"
FUNC_DEF_RE = re.compile(r"def\s+(\w+)\s*\(")


def normalize_text(value: Any) -> str:
    """将任意输入标准化为干净的单行/多行字符串。"""
    return str(value or "").replace("\r\n", "\n").strip()


def listify(value: Any) -> list[str]:
    """把测试列表等字段统一转换为非空的字符串列表。

    兼容 None、list、tuple、numpy/pandas 数组、单个字符串等多种来源。
    """
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, tuple):
        value = list(value)
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    if str(value).strip():
        return [str(value)]
    return []


@dataclass
class CodeRewardConfig:
    """奖励打分配置：权重、超时、bonus/penalty 等。"""

    weight_format: float = 0.05  # 格式正确时的得分权重
    weight_syntax: float = 0.10  # 语法正确时的得分权重
    weight_func_name: float = 0.10  # 函数名正确时的得分权重
    weight_tests: float = 0.75  # 测试通过率的得分权重（占比最大）
    test_timeout: float = 5.0  # 单条 assert 子进程执行超时（秒）
    memory_mb: int = 1024  # 子进程内存上限（MB）
    require_fenced_or_begin: bool = True  # 是否要求输出具备规范代码格式
    bonus_all_tests_pass: float = 0.15  # 全部测试通过时的额外奖励
    penalty_syntax_error: float = 0.05  # 有代码但语法错误时的额外惩罚
    penalty_wrong_func_name: float = 0.03  # 函数名错误时的额外惩罚

    def normalized_weights(self) -> dict[str, float]:
        """将四项主权重归一化，使 format+syntax+func_name+tests 之和为 1。改权重比例时，总分尺度仍稳定"""
        raw = {
            "format": max(0.0, self.weight_format),
            "syntax": max(0.0, self.weight_syntax),
            "func_name": max(0.0, self.weight_func_name),
            "tests": max(0.0, self.weight_tests),
        }
        total = sum(raw.values()) or 1.0
        return {key: value / total for key, value in raw.items()}


@dataclass
class RewardBreakdown:
    """单次打分的完整结果，包含总分、各项检查状态与分项得分。"""

    total: float  # 最终 reward 分数（传给 PPO 的标量）
    format_ok: bool  # 格式检查是否通过
    syntax_ok: bool  # 语法检查是否通过
    func_name_ok: bool  # 函数名检查是否通过
    test_pass_rate: float  # 测试通过率，范围 [0, 1]
    passed_tests: int  # 通过的测试条数
    total_tests: int  # 测试总条数
    expected_func_name: str  # 期望定义的函数名
    extracted_func_names: list[str]  # 从生成代码中提取到的函数名列表
    code: str  # 从模型输出中抽取出的纯代码
    components: dict[str, float] = field(default_factory=dict)  # 各分项得分

    def to_dict(self) -> dict[str, Any]:
        """转换为普通字典，便于日志记录或 API 返回。"""
        return asdict(self)


class CodeRewardEvaluator:
    """代码任务奖励评估器：抽取代码、检查格式/语法/函数名、执行单元测试并汇总得分。"""

    def __init__(self, config: CodeRewardConfig | None = None) -> None:
        self.config = config or CodeRewardConfig()

    def extract_code(self, completion: str) -> str:
        """从模型完整输出中抽取可执行的 Python 代码。

        抽取优先级：
        1. 完整闭合的 Markdown 代码块（取最后一个）
        2. 未闭合的 ``` 围栏起始标记之后的内容
        3. 从第一行像代码的行（def/import/class 等）开始截取到 [DONE] 或结尾
        """
        text = normalize_text(completion)

        # MBPP prompt 中可能多次出现 [BEGIN]，只保留最后一个之后的内容
        if "[BEGIN]" in text:
            text = text.rsplit("[BEGIN]", 1)[-1]
        # 若模型输出了 [DONE]，截断到结束标记之前
        if "[DONE]" in text:
            text = text.split("[DONE]", 1)[0]

        # 优先匹配完整 fenced code block
        fenced = FENCED_CODE_RE.findall(text)#
        '''
        它匹配形如 ```python ... ``` 或 ``` ... ``` 的代码块，并捕获中间的内容。
        findall 会返回所有匹配到的代码内容列表。
        '''
        if fenced:
            return normalize_text(fenced[-1])#多个代码块时取最后一个

        # 兜底：处理只有起始 ```python 但没有闭合 ``` 的情况
        fence_positions = [text.lower().rfind(marker) for marker in ("```python", "```py", "```")]
        fence_pos = max(fence_positions)
        if fence_pos >= 0:
            candidate = text[fence_pos:].split("\n", 1) #从标记开始取到文本末尾
            text = candidate[1] if len(candidate) == 2 else ""
            if "```" in text:
                text = text.split("```", 1)[0]
            return normalize_text(text)

        # 最后兜底：找第一行像代码的行，向后收集直到 [DONE]
        lines: list[str] = []
        raw_lines = text.splitlines()
        first_code_line = 0
        for index, line in enumerate(raw_lines):
            stripped = line.lstrip()
            if stripped.startswith(("import ", "from ", "def ", "class ", "@")):
                first_code_line = index
                break

        for line in raw_lines[first_code_line:]:
            stripped = line.strip()
            if stripped in {"[DONE]", "DONE"}:
                break
            if stripped.startswith("```"):
                continue
            lines.append(line)
        return normalize_text("\n".join(lines))

    def check_format(self, completion: str, code: str) -> bool:
        """检查输出格式是否规范。

        满足以下任一条件即视为格式合格：
        - 含有 Markdown 代码块
        - 含有 [BEGIN] 与 [DONE] 配对标记
        - 至少含有 [BEGIN]（训练 prompt 常以 [BEGIN] 结尾，模型续写代码）
        - 抽取出的代码以 def/class/import/from/@ 开头
        """
        completion = normalize_text(completion)
        if not code:
            return False

        has_fence = bool(FENCED_CODE_RE.search(completion))
        has_begin_done = "[BEGIN]" in completion and "[DONE]" in completion
        has_begin_only = "[BEGIN]" in completion
        starts_like_code = code.lstrip().startswith(("def ", "class ", "import ", "from ", "@"))

        if self.config.require_fenced_or_begin:
            return has_fence or has_begin_done or has_begin_only or starts_like_code
        return bool(code)

    def check_syntax(self, code: str) -> bool:
        """用 ast.parse 做静态语法检查，不实际执行代码。Python 标准库 ast.parse 做静态语法分析；能 parse 就算语法正确"""
        if not code:
            return False
        try:
            ast.parse(code)
            return True
        except SyntaxError:
            return False

    def extract_function_names(self, code: str) -> list[str]:
        """从代码中提取所有 def 定义的函数名。"""
        if not code:
            return []
        return FUNC_DEF_RE.findall(code)

    def infer_expected_function_name(self, meta: dict[str, Any]) -> str:
        """从题目元数据推断期望的函数名。

        优先使用 expected_func_name 字段；否则从 reference_code 中提取第一个 def。
        """
        expected = normalize_text(meta.get("expected_func_name"))
        if expected:
            return expected

        reference_code = normalize_text(meta.get("reference_code"))
        names = self.extract_function_names(reference_code)
        return names[0] if names else ""

    def check_function_name(self, code: str, expected_name: str) -> bool:
        """检查生成代码是否定义了期望的函数名。无期望名时直接返回 True。"""
        if not expected_name:
            return True
        defined = set(self.extract_function_names(code))
        return expected_name in defined

    def _limit_resources(self, memory_mb: int, timeout: float) -> None:
        """在子进程中限制内存、CPU 时间和文件大小，防止失控代码拖垮训练。
        """
        try:
            import resource

            memory_bytes = memory_mb * 1024 * 1024
            cpu_seconds = max(1, int(timeout) + 1)
            resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
            resource.setrlimit(resource.RLIMIT_FSIZE, (10 * 1024 * 1024, 10 * 1024 * 1024))
        except Exception:
            return

    def run_one_assert(
        self,
        code: str,
        setup_code: str,
        test: str,
        timeout: float | None = None,
        memory_mb: int | None = None,
    ) -> dict[str, Any]:
        """在独立子进程中执行单条 assert 测试。
        在独立子进程里，把模型生成的代码和一条单元测试拼在一起执行，判断这条测试是否通过。
        拼接顺序：faulthandler -> setup_code -> 候选代码 -> assert 语句。
        返回 passed、error_type、stdout/stderr 尾部片段。
        """
        timeout = self.config.test_timeout if timeout is None else timeout
        memory_mb = self.config.memory_mb if memory_mb is None else memory_mb

        # 组装完整可执行脚本；空段会被过滤
        runner = "\n\n".join(
            part
            for part in [
                "import faulthandler\nfaulthandler.enable()",  # 卡死时打印堆栈，便于调试
                normalize_text(setup_code),
                normalize_text(code),
                normalize_text(test),
            ]
            if normalize_text(part)
        )

        with tempfile.TemporaryDirectory(prefix="code_rl_reward_") as tmpdir:
            path = Path(tmpdir) / "candidate_test.py"
            path.write_text(runner + "\n", encoding="utf-8")
            env = os.environ.copy()
            env["HOME"] = tmpdir  # 避免子进程写入用户主目录
            try:
                result = subprocess.run(
                    [sys.executable, str(path)],
                    cwd=tmpdir,
                    env=env,
                    text=True,
                    capture_output=True,
                    timeout=timeout,
                    preexec_fn=lambda: self._limit_resources(memory_mb, timeout) if os.name == "posix" else None,
                )
            except subprocess.TimeoutExpired as exc:
                return {"passed": False, "error_type": "timeout", "stderr": str(exc)}

        return {
            "passed": result.returncode == 0,
            "error_type": "" if result.returncode == 0 else "runtime_error",
            "stdout": result.stdout[-1000:],  # 只保留尾部，避免日志过大
            "stderr": result.stderr[-2000:],
        }

    def run_tests(self, code: str, meta: dict[str, Any]) -> tuple[float, int, int, list[dict[str, Any]]]:
        """对元数据中的全部 assert 逐条执行，返回通过率与统计信息。"""
        tests = listify(meta.get("tests"))
        if not tests:
            return 0.0, 0, 0, []

        setup_code = normalize_text(meta.get("setup_code"))
        per_test = [self.run_one_assert(code, setup_code, test) for test in tests]
        passed = sum(1 for item in per_test if item["passed"])
        rate = passed / len(tests)
        return rate, passed, len(tests), per_test

    def score(self, completion: str, meta: dict[str, Any]) -> RewardBreakdown:
        """对一条模型输出完成完整打分，返回 RewardBreakdown。

        计分流程：
        1. 抽取代码
        2. 检查格式、语法、函数名
        3. 执行单元测试
        4. 按归一化权重加权求和
        5. 叠加 bonus（全测通过）与 penalty（语法错/函数名错）
        6. 总分下限截断为 0
        """
        code = self.extract_code(completion)
        weights = self.config.normalized_weights()

        format_ok = self.check_format(completion, code)#格式
        syntax_ok = self.check_syntax(code)#语法
        expected_fn = self.infer_expected_function_name(meta)
        extracted_fns = self.extract_function_names(code)
        func_name_ok = self.check_function_name(code, expected_fn)#函数名
        test_pass_rate, passed_tests, total_tests, _ = self.run_tests(code, meta)#测试

        # 基础分项：通过得满分权重，测试项按通过率比例给分
        components = {
            "format": weights["format"] if format_ok else 0.0,
            "syntax": weights["syntax"] if syntax_ok else 0.0,
            "func_name": weights["func_name"] if func_name_ok else 0.0,
            "tests": weights["tests"] * test_pass_rate if total_tests > 0 else 0.0,
        }
        total = sum(components.values())

        # 额外奖励：全部测试通过时 +bonus（总分可超过 1.0）
        if total_tests > 0 and passed_tests == total_tests:
            components["bonus_all_pass"] = self.config.bonus_all_tests_pass
            total += self.config.bonus_all_tests_pass
        # 额外惩罚：有代码但语法错误或函数名错误
        if code and not syntax_ok:
            components["penalty_syntax"] = -self.config.penalty_syntax_error
            total -= self.config.penalty_syntax_error
        if code and expected_fn and not func_name_ok:
            components["penalty_func_name"] = -self.config.penalty_wrong_func_name
            total -= self.config.penalty_wrong_func_name

        total = max(0.0, total)

        return RewardBreakdown(
            total=total,
            format_ok=format_ok,
            syntax_ok=syntax_ok,
            func_name_ok=func_name_ok,
            test_pass_rate=test_pass_rate,
            passed_tests=passed_tests,
            total_tests=total_tests,
            expected_func_name=expected_fn,
            extracted_func_names=extracted_fns,
            code=code,
            components=components,
        )


class TaskMetaStore:
    """按 task_id 索引的题目元数据查找表。

    元数据来自 code_rl_meta.json，包含测试用例、参考代码、setup_code 等。
    """

    def __init__(self, meta_path: Path) -> None:
        self.meta_path = meta_path
        self.by_task_id: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        """加载 JSON 元数据，兼容 {"tasks": [...]}、list、dict 三种格式。"""
        if not self.meta_path.exists():
            raise FileNotFoundError(f"Missing RL metadata file: {self.meta_path}")

        payload = json.loads(self.meta_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and "tasks" in payload:
            tasks = payload["tasks"]
        elif isinstance(payload, list):
            tasks = payload
        elif isinstance(payload, dict):
            tasks = list(payload.values())
        else:
            raise ValueError(f"Unsupported metadata format in {self.meta_path}")

        for item in tasks:
            task_id = str(item.get("task_id", "")).strip()
            if task_id:
                self.by_task_id[task_id] = item

    def get(self, task_id: str) -> dict[str, Any] | None:
        """按 task_id 查询题目元数据，找不到返回 None。"""
        return self.by_task_id.get(str(task_id))

    @staticmethod
    def extract_task_id(text: str) -> str | None:
        """从整条 message 中提取 [RL_TASK_ID:xxx] 标记里的任务 ID。"""
        match = TASK_ID_RE.search(text or "")
        return match.group(1) if match else None


def split_prompt_and_completion(message: str) -> tuple[str, str]:
    """将完整 message 拆分为 (prompt, completion)。

    通过 Qwen 等 chat 模板中的 assistant 分隔标记定位模型生成部分；
    找不到标记时，将整段文本同时作为 prompt 和 completion（兜底）。
    """
    text = message or ""

    assistant_markers = (
        "<|im_start|>assistant",
        "<|start_header_id|>assistant",
        "\nassistant\n",
    )
    for marker in assistant_markers:
        if marker in text:
            _, completion = text.rsplit(marker, 1)
            # 去掉 chat 模板中的结束特殊 token
            for token in ("<|im_end|>", "", "<|eot_id|>", "<|endoftext|>"):
                completion = completion.replace(token, "")
            return text, completion.strip()

    return text, text


def score_message(message: str, meta_store: TaskMetaStore, evaluator: CodeRewardEvaluator) -> RewardBreakdown:
    """Reward Server 的主入口：对一条 HTTP 请求中的 message 完成打分。

    流程：
    1. 拆分出模型 completion
    2. 提取 [RL_TASK_ID:xxx]
    3. 查元数据并调用 evaluator.score
    4. 缺少 task_id 或元数据时返回 0 分
    """
    _, completion = split_prompt_and_completion(message)
    task_id = TaskMetaStore.extract_task_id(message)
    if not task_id:
        return RewardBreakdown(
            total=0.0,
            format_ok=False,
            syntax_ok=False,
            func_name_ok=False,
            test_pass_rate=0.0,
            passed_tests=0,
            total_tests=0,
            expected_func_name="",
            extracted_func_names=[],
            code="",
            components={"error": 0.0},
        )

    meta = meta_store.get(task_id)
    if meta is None:
        return RewardBreakdown(
            total=0.0,
            format_ok=False,
            syntax_ok=False,
            func_name_ok=False,
            test_pass_rate=0.0,
            passed_tests=0,
            total_tests=0,
            expected_func_name="",
            extracted_func_names=[],
            code="",
            components={"missing_meta": 0.0},
        )

    return evaluator.score(completion, meta)
