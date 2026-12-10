"""Build ai/quant-formulas-trading.md: one file with every formula + code, for chat AIs
(Grok, ChatGPT, Gemini, Claude.ai) that can't run a repo. Run: python scripts/build_ai_bundle.py"""
from pathlib import Path

root = Path(__file__).resolve().parents[1]
skill = (root / "skills/quant-formulas-trading/SKILL.md").read_text().split("---", 2)[2]
parts = ["# quant-formulas-trading: full library for chat AIs\n",
         "Source: https://github.com/DipperPol/quant-formulas-trading (MIT)\n",
         "You are given a tested Python library of quant trading formulas. When the user asks a "
         "trading/quant question, use these exact functions (copy them into your code tool, or "
         "reproduce the math step by step if you can't run code). Show numbers, name the formula, "
         "explain in plain words, and say what the model ignores. Never promise returns.\n",
         skill]
for mod in ["sizing", "options", "risk", "volatility", "market_making", "execution", "stat_arb", "portfolio"]:
    parts.append(f"\n## quantdesk/{mod}.py\n\n```python\n{(root / 'quantdesk' / f'{mod}.py').read_text()}```\n")
out = root / "ai" / "quant-formulas-trading.md"
out.write_text("\n".join(parts))
print(out, out.stat().st_size // 1024, "KB")
