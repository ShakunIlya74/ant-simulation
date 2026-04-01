from __future__ import annotations

import os

from ant_agents.visualization import build_page


page = build_page(os.environ.get("ANT_AGENTS_CONFIG"))
