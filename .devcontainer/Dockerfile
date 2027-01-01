FROM mcr.microsoft.com/devcontainers/base:resolute

RUN apt-get update \
    && apt-get install -y shfmt \
    && rm -rf /var/lib/apt/lists/*

USER vscode

RUN archive="$(mktemp)" \
    && curl -fsSL 'https://github.com/async-profiler/async-profiler/releases/download/v4.6/async-profiler-4.6-linux-x64.tar.gz' -o "$archive" \
    && mkdir -p /home/vscode/async-profiler \
    && tar -xzf "$archive" --strip-components=1 -C /home/vscode/async-profiler \
    && rm "$archive"

RUN printf '\n%s\n' \
    'export MAVEN_REPOSITORY="$HOME/.m2/repository"' \
    'export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu"' \
    'export PATH="$HOME/async-profiler/bin:$PATH"' \
    >> /home/vscode/.bashrc
