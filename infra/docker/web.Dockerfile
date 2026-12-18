# syntax=docker/dockerfile:1.7
# VirtualCell3D web image: build the Vite bundle with pnpm, serve it with nginx and
# reverse-proxy /api + /healthz to the `api` service.
# Build context is the repository root:
#   docker build -f infra/docker/web.Dockerfile -t virtualcell3d/web:local .
FROM node:20-alpine AS build

WORKDIR /repo

RUN npm install -g pnpm@9.12.0

# Empty base URL => the bundle calls same-origin /api/v1 and nginx proxies it to api:8000.
ARG VITE_API_BASE_URL=""
ENV VITE_API_BASE_URL=${VITE_API_BASE_URL}

COPY package.json pnpm-workspace.yaml ./
COPY packages/contracts/package.json packages/contracts/package.json
COPY apps/web/package.json apps/web/package.json
RUN pnpm install --filter @vcell/web... --no-frozen-lockfile

COPY packages/contracts packages/contracts
COPY apps/web apps/web
RUN pnpm --filter @vcell/web build

FROM nginx:1.27-alpine AS runtime

COPY infra/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /repo/apps/web/dist /usr/share/nginx/html

EXPOSE 80

HEALTHCHECK --interval=10s --timeout=3s --retries=6 \
    CMD wget -q -O /dev/null http://127.0.0.1/ || exit 1

CMD ["nginx", "-g", "daemon off;"]
