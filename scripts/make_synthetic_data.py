"""합성 데이터 CSV 생성: python scripts/make_synthetic_data.py [출력경로]"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from synthetic import make_synthetic  # noqa: E402

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "synthetic_nhis.csv"
    make_synthetic().to_csv(out, index=False, encoding="utf-8-sig")
    print(f"저장: {out}")
