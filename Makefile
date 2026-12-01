.PHONY: dev server web test check build-web

dev:
	./scripts/dev-workbench.sh

server:
	cargo run --release -p soundex-server -- --bind $${SOUNDEX_SERVER_BIND:-127.0.0.1:4780}

web:
	pnpm --dir web dev -- --host 127.0.0.1 --port 5173

build-web:
	pnpm --dir web check
	pnpm --dir web exec svedocs check --strict
	pnpm --dir web build:static

test:
	cargo test --locked --workspace
	cd training && .venv/bin/python -m pytest -q tests/test_stereo_native_parity.py tests/test_score_abx_p123.py

check:
	cargo fmt --all -- --check
	cargo clippy --locked --workspace --all-targets -- -D warnings
	training/.venv/bin/python training/scripts/check_documentation.py
	pnpm --dir web check
	pnpm --dir web exec svedocs check --strict
