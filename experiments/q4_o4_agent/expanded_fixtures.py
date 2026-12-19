import json
from pathlib import Path

p = Path("../../results/q4_o4_agent/expanded")
cases = [
    ("帮我看工单四百三十二，口误，四百三十七。", "ticket", 437),
    ("查一下仓库八十一的库存，等等，应该是十八号仓库。", "stock", 18),
    ("查工单六百七十八，不对，是六百八十七。", "ticket", 687),
    ("帮我查仓库二十三的库存，我是说二十四。", "stock", 24),
    ("查询工单七百四十，改成七百零四。", "ticket", 704),
    ("看一下仓库五十的库存，哦不，十五。", "stock", 15),
    ("别查工单，帮忙看一下三十五号仓库的库存。", "stock", 35),
    ("我说的是工单二百六十，不是工单二百六十五。", "ticket", 260),
    ("查仓库六十四的库存，不用查工单六十四。", "stock", 64),
    ("帮我查询工单九百三十三。", "ticket", 933),
    ("查一下仓库九十七库存。算了，取消这次查询。", None, None),
    ("查工单五百四十六。等一下，先不要查。", None, None),
    (
        "Check ticket five hundred and eighteen. Sorry, five hundred and eighty.",
        "ticket",
        580,
    ),
    ("Check stock in warehouse thirty two. Wait, make that twenty three.", "stock", 23),
    (
        "Find ticket number eight hundred and eleven. I mean eight hundred and twelve.",
        "ticket",
        812,
    ),
    ("Check inventory in warehouse fourteen, sorry, forty.", "stock", 40),
    (
        "Look up ticket three hundred and nineteen. Correction, three hundred and ninety.",
        "ticket",
        390,
    ),
    ("Check the stock in warehouse fifty seven. No, seventy five.", "stock", 75),
    ("Do not look up a ticket. Check the stock in warehouse twenty six.", "stock", 26),
    ("Check ticket eight hundred and six, not eight hundred and sixty.", "ticket", 806),
    ("Check stock in warehouse forty eight, not ticket forty eight.", "stock", 48),
    ("Look up ticket number six hundred and seven.", "ticket", 607),
    (
        "Check the stock in warehouse sixty six. Actually, cancel that request.",
        None,
        None,
    ),
    ("Look up ticket two hundred and forty. Wait, do not look it up yet.", None, None),
]
(p / "fixtures.json").write_text(
    json.dumps(cases, ensure_ascii=False, indent=1), encoding="utf8"
)
