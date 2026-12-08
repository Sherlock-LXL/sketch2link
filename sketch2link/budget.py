"""跨候选与回退共用的搜索预算；最终运动学校验不受此预算截断。"""

import time


class SearchExhausted(Exception):
    pass


class SearchBudget:
    def __init__(self, seconds=12.0):
        self.seconds = seconds
        self.deadline = time.perf_counter() + seconds
        self.exhausted = False

    def check(self):
        if time.perf_counter() >= self.deadline:
            self.exhausted = True
            raise SearchExhausted("search_time_budget")
