import collections
import math
import os
import time


def get_env_params():
    """
    从环境变量中获取参数，如果存在则覆盖默认值，并返回所有参数的字典。
    """
    params = {}
    params["enable_relaxed_repeat_detection"] = bool(
        int(os.getenv("REASONER_EARLY_THINK_STOPPING_REPEAT_DETECTION_RELAXED_ENABLED", "0"))
    )
    params["min_length"] = int(os.getenv("REASONER_EARLY_THINK_STOPPING_REPEAT_DETECTION_MIN_LENGTH", 5))
    params["min_repeats"] = int(os.getenv("REASONER_EARLY_THINK_STOPPING_REPEAT_DETECTION_MIN_REPEATS", 5))
    params["max_length"] = int(os.getenv("REASONER_EARLY_THINK_STOPPING_REPEAT_DETECTION_MAX_LENGTH", 800))
    params["min_length_relaxed"] = int(
        os.getenv("REASONER_EARLY_THINK_STOPPING_REPEAT_DETECTION_MIN_LENGTH_RELAXED", 5)
    )
    params["min_repeats_relaxed"] = int(
        os.getenv("REASONER_EARLY_THINK_STOPPING_REPEAT_DETECTION_MIN_REPEATS_RELAXED", 5)
    )
    params["max_length_relaxed"] = int(
        os.getenv("REASONER_EARLY_THINK_STOPPING_REPEAT_DETECTION_MAX_LENGTH_RELAXED", 50)
    )
    params["max_check_blocks_relaxed"] = int(
        os.getenv(
            "REASONER_EARLY_THINK_STOPPING_REPEAT_DETECTION_MAX_CHECK_BLOCKS_RELAXED",
            10,
        )
    )
    params["similarity_threshold_relaxed"] = float(
        os.getenv(
            "REASONER_EARLY_THINK_STOPPING_REPEAT_DETECTION_SIMILARITY_THRESHOLD_RELAXED",
            0.8,
        )
    )
    params["base"] = int(os.getenv("REASONER_EARLY_THINK_STOPPING_REPEAT_DETECTION_BASE", 257))
    params["mod"] = int(os.getenv("REASONER_EARLY_THINK_STOPPING_REPEAT_DETECTION_MOD", 10**9 + 7))

    return params


class TokenRepeatDetector:
    def __init__(
        self,
        min_length=5,
        min_repeats=5,
        max_length=100,
        min_length_relaxed=None,
        min_repeats_relaxed=None,
        max_length_relaxed=50,
        max_check_blocks_relaxed=10,
        similarity_threshold_relaxed=0.8,
        base=257,
        mod=10**9 + 7,
        enable_relaxed_repeat_detection=False,
    ):
        """
        初始化 TokenRepeatDetector 对象。

        参数：
          - min_length: 严格重复检测的候选重复子串的最小有效长度
          - min_repeats: 严格重复检测的至少连续重复的次数要求
          - max_length: 严格重复检测最大候选子串长度（默认100）
          - min_length_relaxed: 不严格重复检测的候选重复子串的最小有效长度
          - min_repeats_relaxed: 不严格重复检测的至少连续重复的次数要求
          - max_length_relaxed: 不严格重复检测时的最大候选子串长度（默认50）
          - max_check_blocks_relaxed: 用于不严格重复检测时，最大检查块数（默认10）
          - similarity_threshold_relaxed: 用于不严格重复检测时的词频相似度阈值（默认0.8）
          - base: 滚动哈希算法中的基数（默认257）
          - mod: 滚动哈希算法中的模数（默认10**9 + 7）
          - enable_relaxed_repeat_detection: 是否启动不严格重复检测
        """
        # 直接使用传入的参数
        self.min_length = min_length
        self.min_repeats = min_repeats
        self.max_length = max_length
        self.min_length_relaxed = min_length_relaxed
        self.min_repeats_relaxed = min_repeats_relaxed
        self.max_length_relaxed = max_length_relaxed
        self.max_check_blocks_relaxed = max_check_blocks_relaxed
        self.similarity_threshold_relaxed = similarity_threshold_relaxed
        self.enable_relaxed_repeat_detection = enable_relaxed_repeat_detection

        self.base = base
        self.mod = mod
        self.tokens = []  # 当前所有 token ids
        self.prefix = [0]  # 前缀哈希数组，prefix[i] 表示 tokens[:i] 的哈希值
        self.power = [1]  # 幂数组，power[i] = base**i % mod

    def update(self, new_tokens):
        """
        增量更新 token 列表和滚动哈希预处理数据。

        参数：
          - new_tokens: 新追加的 token ids
        """
        for token in new_tokens:
            new_hash = (self.prefix[-1] * self.base + token) % self.mod
            self.prefix.append(new_hash)
            new_power = (self.power[-1] * self.base) % self.mod
            self.power.append(new_power)
        self.tokens.extend(new_tokens)

    def get_hash(self, i, j):
        """
        在 O(1) 时间内返回子串 tokens[i:j] 的哈希值。

        参数：
          - i: 子串起始位置
          - j: 子串结束位置（不包含）

        返回：
          - 子串的哈希值
        """
        return (self.prefix[j] - self.prefix[i] * self.power[j - i]) % self.mod

    def calculate_word_freq(self, token_list):
        """
        计算 token 列表中的词频（使用 Counter）

        参数：
          - token_list: 待计算词频的 token 列表

        返回：
          - 词频字典（每个 token 出现的次数）
        """
        return dict(collections.Counter(token_list))

    def cosine_similarity(self, freq1, freq2):
        """
        计算两个词频字典的余弦相似度。

        参数：
          - freq1: 第一个词频字典
          - freq2: 第二个词频字典

        返回：
          - 余弦相似度（0到1之间的浮动值）
        """
        intersection = set(freq1.keys()) & set(freq2.keys())
        numerator = sum([freq1[x] * freq2[x] for x in intersection])
        sum1 = sum([freq1[x] ** 2 for x in freq1])
        sum2 = sum([freq2[x] ** 2 for x in freq2])
        denominator = math.sqrt(sum1) * math.sqrt(sum2)
        if denominator == 0:
            return 0.0
        return float(numerator) / denominator

    def detect_strict_repeat(self, min_length, min_repeats, max_length):
        """
        严格重复检测：检查是否存在完全相同的子串。

        将新 tokens 追加到已有 tokens 中，并检测尾部是否存在连续重复的候选子串。

        检测要求：
          1. 候选子串为尾部 l 个 token（l 在 min_length 到 max_length 范围内）。
          2. 候选子串的有效长度不少于 min_length。
          3. 从尾部向前扫描，若连续相邻块与候选子串完全相同，
             连续重复次数达到 min_repeats 时立即返回结果。

        参数：
          - new_tokens: 新追加的 token ids
          - min_length: 可选，覆盖构造时设定的 min_length（不计空白）
          - min_repeats: 可选，覆盖构造时设定的 min_repeats
          - max_length: 可选，候选子串检测时的最大长度限制

        返回值：
          若检测到符合条件的重复子串，则返回一个元组：
             (重复子串在文本中最左侧的起始位置, 重复子串, 重复次数, 各次出现的起始索引列表)
          若没有找到，则返回 None。
        """
        L = len(self.tokens)

        if L < min_length * min_repeats:
            return None, None, None, None, None

        # 候选子串的最大长度不超过 L // min_repeats，
        # 如果指定了 max_length，则候选上限为二者中的较小值
        candidate_upper = L // min_repeats
        if max_length is not None:
            candidate_upper = min(candidate_upper, max_length)

        for l in range(min_length, candidate_upper + 1):
            candidate = self.tokens[-l:]
            candidate_hash = self.get_hash(L - l, L)
            count = 1  # 尾部这段已经算一次
            positions = [L - l]
            pos = L - l

            while pos - l >= 0 and self.get_hash(pos - l, pos) == candidate_hash:
                count += 1
                pos -= l
                positions.append(pos)

            if count >= min_repeats:
                positions = positions[::-1]  # 翻转为从小到大排序
                # 新增检查：候选块在连续区域之外不应出现
                # 暂时去除安全机制 if any(self.tokens[i:i+l] == candidate for i in range(positions[0])):
                # 暂时去除安全机制     continue  # 如果在连续区域之前出现，则跳过
                return positions[0], candidate, count, positions, "strict"
        return None, None, None, None, None

    def detect_relaxed_repeat(
        self,
        min_length,
        min_repeats,
        max_length=None,
        max_check_blocks=None,
        similarity_threshold=None,
    ):
        """
        不严格重复检测：通过词频相似性判断是否存在重复。

        参数：
          - min_length: 不严格重复检测的最小候选子串长度
          - min_repeats: 不严格重复检测的最小重复次数
          - max_length: 不严格重复检测时的最大候选子串长度（默认为50）
          - max_check_blocks: 最大检查块数（默认为10）
          - similarity_threshold: 词频相似度的阈值（默认为0.8）

        返回：
          - (起始位置, 重复子串, 重复次数, 位置列表, 重复类型) 或 None
        """

        if max_length is None:
            max_length = self.max_length_relaxed
        if max_check_blocks is None:
            max_check_blocks = self.max_check_blocks_relaxed
        if similarity_threshold is None:
            similarity_threshold = self.similarity_threshold_relaxed

        L = len(self.tokens)

        if L < min_length * min_repeats:
            return None, None, None, None, None

        # 候选子串的最大长度不超过 L // min_repeats，
        candidate_upper = L // min_repeats
        candidate_upper = min(candidate_upper, max_length)

        for l in range(min_length, candidate_upper + 1):
            candidate = self.tokens[-l:]
            candidate_freq = self.calculate_word_freq(candidate)

            count = 1  # 尾部这段已经算一次
            positions = [L - l]
            pos = L - l

            min_index_to_search = L - l * max_check_blocks
            if min_index_to_search < 0:
                min_index_to_search = 0

            while pos - l >= min_index_to_search:
                prev_tokens = self.tokens[pos - l : pos]
                prev_freq = self.calculate_word_freq(prev_tokens)

                similarity = self.cosine_similarity(candidate_freq, prev_freq)

                if similarity >= similarity_threshold:  # 设置一个相似度阈值，0.8 可以调整
                    count += 1
                    positions.append(pos)

                pos -= l
                if count >= min_repeats:
                    positions = positions[::-1]  # 翻转为从小到大排序
                    return positions[0], candidate, count, positions, "relaxed"

        return None, None, None, None, None

    def detect(self, new_tokens, min_length=None, min_repeats=None, max_length=None):
        """
        综合检测方法：
          1. 严格重复检测：通过滚动哈希检测严格匹配的重复。
          2. 不严格重复检测：通过词频相似性检测相似的重复。

        参数：
          - new_tokens: 新追加的 token ids
          - min_length: 严格重复检测的最小候选子串长度
          - min_repeats: 严格重复检测的最小重复次数
          - max_length: 不严格重复检测时的最大候选子串长度（可选）

        返回：
          - 检测到的重复子串和位置信息，包含重复类型（'strict' 或 'relaxed'）
          - 若未检测到重复，则返回 None
        """
        if min_length is None:
            min_length = self.min_length
        if min_repeats is None:
            min_repeats = self.min_repeats
        if max_length is None:
            max_length = self.max_length

        self.update(new_tokens)

        strict_result = self.detect_strict_repeat(min_length, min_repeats, max_length)
        if strict_result[0] is not None:
            return strict_result

        if self.enable_relaxed_repeat_detection:
            relaxed_result = self.detect_relaxed_repeat(self.min_length_relaxed, self.min_repeats_relaxed)
            return relaxed_result
        else:
            return strict_result


def test_token_repeat_detector():
    test_cases = [
        {
            "description": "空 token 列表",
            "min_length": 5,
            "min_repeats": 2,
            "updates": [[]],
            "expected": None,
            "max_length": None,
        },
        {
            "description": "没有重复 token",
            "min_length": 5,
            "min_repeats": 2,
            "updates": [[1, 2, 3, 4, 5]],
            "expected": None,
            "max_length": None,
        },
        {
            "description": "正好连续重复 min_repeats 次",
            "min_length": 3,
            "min_repeats": 3,
            "updates": [[1, 2, 3], [1, 2, 3], [1, 2, 3]],
            "expected": ("strict", [1, 2, 3]),
            "max_length": None,
        },
        {
            "description": "重复 token 中包含空白，空白不计入有效长度",
            "min_length": 2,
            "min_repeats": 4,
            "updates": [[1, 2], [1, 2], [1, 2], [1, 2]],
            "expected": ("strict", [1, 2]),
            "max_length": None,
        },
        {
            "description": "重复 token 出现但不连续",
            "min_length": 2,
            "min_repeats": 2,
            "updates": [[1], [2], [3], [1], [2]],
            "expected": None,
            "max_length": None,
        },
        {
            "description": "候选块有效长度正好等于 min_length（去除空白后）",
            "min_length": 3,
            "min_repeats": 3,
            "updates": [[1, 2, 3], [1, 2, 3], [1, 2, 3]],
            "expected": ("strict", [1, 2, 3]),
            "max_length": None,
        },
        {
            "description": "文本长度不足以容纳重复块",
            "min_length": 5,
            "min_repeats": 3,
            "updates": [[1, 2]],
            "expected": None,
            "max_length": None,
        },
        {
            "description": "使用 max_length 限制",
            "min_length": 3,
            "min_repeats": 3,
            "updates": [[5, 6, 7], [5, 6, 7], [5, 6, 7]],
            "expected": ("strict", [5, 6, 7]),
            "max_length": 3,
        },
        {
            "description": "复杂的重复模式（更多的重复次数）",
            "min_length": 3,
            "min_repeats": 5,
            "updates": [[1, 2, 3], [1, 2, 3], [1, 2, 3], [1, 2, 3], [1, 2, 3]],
            "expected": ("strict", [1, 2, 3]),
            "max_length": None,
        },
        {
            "description": "Token 长度刚好达到最大值",
            "min_length": 4,
            "min_repeats": 3,
            "updates": [[1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4]],
            "expected": ("strict", [1, 2, 3, 4]),
            "max_length": 4,
        },
        {
            "description": "只存在严格重复",
            "min_length": 3,
            "min_repeats": 3,
            "min_length_relaxed": 4,
            "min_repeats_relaxed": 2,
            "updates": [[1, 2, 3], [1, 2, 3], [1, 2, 3]],
            "expected": ("strict", [1, 2, 3]),
            "max_length": None,
        },
        {
            "description": "同时存在严格重复和不严格重复",
            "min_length": 3,
            "min_repeats": 3,
            "min_length_relaxed": 3,
            "min_repeats_relaxed": 4,
            "updates": [
                [28, 19, 13, 2030, 91],
                [45, 91, 765, 45, 91],
                [374, 91, 45, 91, 374],
                [220, 16, 8651, 45, 91],
                [374, 220, 16, 91, 45],
                [1, 2, 3],
                [1, 2, 3],
                [1, 2, 3],
            ],
            "expected": ("strict", [1, 2, 3]),
            "max_length": None,
        },
        {
            "description": "没有重复",
            "min_length": 3,
            "min_repeats": 3,
            "min_length_relaxed": 4,
            "min_repeats_relaxed": 5,
            "updates": [[1, 2, 4], [5, 6, 7]],
            "expected": None,
            "max_length": None,
        },
    ]

    for idx, case in enumerate(test_cases, start=1):
        print(f"Test Case {idx}: {case['description']}")
        # 获取环境变量并传入构造函数
        env_params = get_env_params()
        env_params.update(
            dict(
                min_length=case["min_length"],
                min_repeats=case["min_repeats"],
                max_length=case.get("max_length", env_params["max_length"]),
                min_length_relaxed=case.get("min_length_relaxed", env_params["min_length_relaxed"]),
                min_repeats_relaxed=case.get("min_repeats_relaxed", env_params["min_repeats_relaxed"]),
            )
        )
        print(env_params)
        detector = TokenRepeatDetector(**env_params)
        result = None
        for update in case["updates"]:
            result = detector.detect(update)
        if result:
            repeat_type, candidate = result[4], result[1]
            print(f"  Detected {repeat_type} repeat candidate:", candidate)
        else:
            print("  No candidate detected")
        expected = case["expected"]
        if expected is None:
            if result[0] is None:
                print("  PASS")
            else:
                print("  FAIL: expected None but got a candidate")
        else:
            if result is not None and (result[4], result[1]) == expected:
                print("  PASS")
            else:
                print("  FAIL: expected candidate:", expected)
        print()


def time_test():
    """
    耗时测试：构造一个较大的 token list，不断追加重复块，测试 detect 方法的性能。
    """
    detector = TokenRepeatDetector(min_length=50, min_repeats=10)
    block = [1, 2, 3, 4, 5]  # 构造重复块
    n = 10000  # 追加 10000 次重复块
    start_time = time.time()
    for _ in range(n):
        result = detector.detect(block)
    end_time = time.time()
    print("Time Test:")
    print(f"Added {n} blocks, total time: {end_time - start_time:.4f} seconds")
    if result:
        start_index, candidate, count, positions = result
        print("Final candidate:", candidate)
        print("Count:", count, "Positions:", positions[:5], "...")
    else:
        print("No candidate detected")


if __name__ == "__main__":
    os.environ["REASONER_EARLY_THINK_STOPPING_REPEAT_DETECTION_RELAXED_ENABLED"] = "1"
    test_token_repeat_detector()
    print("-" * 40)
