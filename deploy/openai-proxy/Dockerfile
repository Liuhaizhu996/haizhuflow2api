FROM python:3.13-slim-bookworm

ARG UV_VERSION=0.11.21

LABEL org.opencontainers.image.title="gflow OpenAI-compatible proxy" \
      org.opencontainers.image.description="Linux runtime for gflow-cli with Google Chrome, Playwright, and a virtual display" \
      org.opencontainers.image.source="https://github.com/ffroliva/gflow-cli"

ENV DEBIAN_FRONTEND=noninteractive \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PLAYWRIGHT_BROWSERS_PATH=/ms-playwright \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUTF8=1 \
    PYTHONUNBUFFERED=1

# gflow's verified browser strategy requires branded Google Chrome at both
# /usr/bin/google-chrome (interactive auth) and /opt/google/chrome/chrome
# (Playwright channel="chrome"). Chromium alone is not an equivalent fallback.
RUN set -eux; \
    test "$(dpkg --print-architecture)" = "amd64"; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
        bash \
        ca-certificates \
        curl \
        dbus-x11 \
        gnupg \
        openbox \
        x11vnc \
        xauth \
        xvfb \
        novnc \
        websockify; \
    install -d -m 0755 /etc/apt/keyrings; \
    curl -fsSL https://dl.google.com/linux/linux_signing_key.pub \
        -o /tmp/google-chrome-signing-key.pub; \
    gpg --dearmor --batch --yes \
        --output /etc/apt/keyrings/google-chrome.gpg \
        /tmp/google-chrome-signing-key.pub; \
    echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/google-chrome.gpg] https://dl.google.com/linux/chrome/deb/ stable main" \
        > /etc/apt/sources.list.d/google-chrome.list; \
    apt-get update; \
    apt-get install -y --no-install-recommends google-chrome-stable; \
    test -x /usr/bin/google-chrome; \
    test -x /opt/google/chrome/chrome; \
    rm -f /tmp/google-chrome-signing-key.pub; \
    rm -rf /var/lib/apt/lists/*

RUN python -m pip install --no-cache-dir "uv==${UV_VERSION}"

WORKDIR /app

# Keep the build context small and deterministic. The matching root
# .dockerignore excludes local profiles, virtualenvs, caches, and generated media.
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src

RUN set -eux; \
    uv sync --frozen --no-dev --no-editable; \
    uv run --no-sync python -m playwright install --with-deps chromium; \
    chmod -R a+rX /ms-playwright; \
    rm -rf /root/.cache /var/lib/apt/lists/*

# Chrome cannot use gflow's sandbox-preserving launch flags as root. Auth,
# Playwright, the API, and both persistent volumes therefore share one fixed UID.
RUN set -eux; \
    groupadd --gid 10001 gflow; \
    useradd --uid 10001 --gid 10001 --create-home \
        --home-dir /home/gflow --shell /bin/bash gflow; \
    install -d -o 10001 -g 10001 -m 0700 \
        /data/gflow \
        /data/output \
        /home/gflow/.cache \
        /home/gflow/.config \
        /tmp/gflow-runtime; \
    install -d -m 1777 /tmp/.X11-unix

COPY --chmod=0755 deploy/openai-proxy/entrypoint.sh /usr/local/bin/gflow-entrypoint

ENV PATH="/app/.venv/bin:${PATH}" \
    HOME=/home/gflow \
    XDG_RUNTIME_DIR=/tmp/gflow-runtime \
    DISPLAY=:99 \
    CHROME_BINARY=/opt/google/chrome/chrome \
    GFLOW_CLI_HOME=/data/gflow \
    GFLOW_CLI_OUTPUT_DIR=/data/output \
    GFLOW_CLI_HEADLESS=false

USER 10001:10001

EXPOSE 8000 6080

ENTRYPOINT ["/usr/local/bin/gflow-entrypoint"]
CMD ["gflow-openai", "serve", "--host", "0.0.0.0", "--port", "8000"]
