# syntax=docker/dockerfile:1.7
# Multi-stage build for BitOS Intelligence (T-12.11).
FROM rust:1-bookworm AS builder
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
RUN cargo build --release --locked -p bitos-ai-cli --features simd

FROM debian:bookworm-slim AS runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --home-dir /var/lib/bitos-ai --create-home --shell /usr/sbin/nologin bitos
COPY --from=builder /src/target/release/bitos-ai /usr/local/bin/bitos-ai
COPY configs/default.toml /etc/bitos-ai/config.toml
COPY docs/man/bitos-ai.1 /usr/share/man/man1/bitos-ai.1

ENV BITOS_AI_HOME=/var/lib/bitos-ai \
    HOME=/var/lib/bitos-ai
VOLUME ["/var/lib/bitos-ai"]
EXPOSE 8080
USER 10001:10001
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8080/health/live || exit 1
ENTRYPOINT ["bitos-ai"]
CMD ["serve", "--bind", "0.0.0.0:8080", "--config", "/etc/bitos-ai/config.toml"]
