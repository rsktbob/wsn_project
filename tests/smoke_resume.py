"""--resume：跑到一半中斷再續跑，結果要和一次跑完相同（時間欄位除外）。"""

import contextlib
import csv
import io
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import experiment_algorithms as experiment

ALGORITHMS = ("ga", "quantum_region_se_pri")
RUNS = 2


def run(result_dir, *extra, seed="7"):
    sys.argv = [
        "experiment_algorithms.py", "--algorithm", *ALGORITHMS, "--runs", str(RUNS),
        "--seed", seed, "--evaluate", "200", "--max-rounds", "2",
        "--maps", "data/MAP_TEST/806464_RAND/RAND01",
        "--result-dir", str(result_dir), *extra,
    ]
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        experiment.main()
    return output.getvalue()


def read_results(root):
    """所有 CSV 的內容，去掉時間欄位。"""
    results = {}
    for path in sorted(root.glob("*/*/*.csv")):
        with path.open(newline="", encoding="utf-8") as csv_file:
            results[str(path.relative_to(root))] = [
                {key: value for key, value in row.items() if "elapsed" not in key}
                for row in csv.DictReader(csv_file)
            ]
    return results


def main():
    # 結果放在專案內的 tmp/，離開 with 會自動清掉。
    with tempfile.TemporaryDirectory(dir=PROJECT_ROOT / "tmp") as folder:
        folder = Path(folder)
        run(folder, "--experiment-name", "full")
        expected = read_results(folder / "full")
        assert len(expected) == 2 * len(ALGORITHMS)

        # 第 3 場開始前中斷，最後一行再弄成只寫了一半。
        original, finished = experiment.run_case, []

        def interrupted(name, run_id, args):
            if len(finished) == 2:
                raise KeyboardInterrupt
            finished.append(name)
            return original(name, run_id, args)

        experiment.run_case = interrupted
        try:
            run(folder, "--experiment-name", "half")
            raise AssertionError("the run should have been interrupted")
        except KeyboardInterrupt:
            pass
        half = folder / "half"
        assert not read_results(half)
        with (half / "cases.jsonl").open("a", encoding="utf-8") as log:
            log.write('{"index": 2, "summ')

        # 設定不同要報錯，而且不能跑任何一場。
        try:
            run(folder, "--resume", str(half), seed="8")
            raise AssertionError("different settings must be rejected")
        except SystemExit as error:
            assert "seed" in str(error)

        rerun = []

        def counted(name, run_id, args):
            rerun.append(name)
            return original(name, run_id, args)

        experiment.run_case = counted
        run(folder, "--resume", str(half))
        assert len(rerun) == RUNS * len(ALGORITHMS) - 2
        assert read_results(half) == expected

        # 全部完成後再續跑一次：一場都不用跑，結果不變；平行模式也一樣。
        rerun.clear()
        run(folder, "--resume", str(half), "--execution", "parallel", "--jobs", "2")
        assert not rerun
        assert read_results(half) == expected
        experiment.run_case = original

        # 平行跑的結果與存檔也相同。
        run(folder, "--experiment-name", "parallel", "--execution", "parallel", "--jobs", "4")
        assert read_results(folder / "parallel") == expected
        lines = (folder / "parallel" / "cases.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1 + RUNS * len(ALGORITHMS)
    print("smoke_resume_ok")


if __name__ == "__main__":
    main()
