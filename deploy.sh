#!/bin/bash

set -e

RED="\033[0;31m"
GREEN="\033[0;32m"
YELLOW="\033[1;33m"
BLUE="\033[0;34m"
NC="\033[0m"

# Default to production
ENV="${2:-prod}"

if [ "$ENV" = "dev" ]; then
    COMPOSE_FILE="development.yml"
    CONTAINER_NAME="voice-detector-dev"
    PORT="8003"
else
    COMPOSE_FILE="production.yml"
    CONTAINER_NAME="voice-detector-prod"
    PORT="8001"
fi

log_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

log_env() {
    if [ "$ENV" = "dev" ]; then
        echo -e "${BLUE}[DEV]${NC} $1"
    else
        echo -e "${GREEN}[PROD]${NC} $1"
    fi
}

create_network() {
    if ! docker network ls | grep -q "connecta-network"; then
        log_info "Creating connecta-network..."
        docker network create connecta-network
    fi
}

build() {
    log_env "Building Docker image ($COMPOSE_FILE)..."
    docker compose -f $COMPOSE_FILE build --no-cache
    log_info "Build completed successfully"
}

start() {
    create_network
    log_env "Starting $CONTAINER_NAME..."
    docker compose -f $COMPOSE_FILE up -d
    log_info "$CONTAINER_NAME started successfully"
    log_info "Service running at http://localhost:$PORT"
}

stop() {
    log_env "Stopping $CONTAINER_NAME..."
    docker compose -f $COMPOSE_FILE down --remove-orphans
    log_info "$CONTAINER_NAME stopped"
}

restart() {
    stop
    start
}

logs() {
    docker compose -f $COMPOSE_FILE logs -f --tail=100
}

status() {
    log_env "Service status ($CONTAINER_NAME):"
    docker compose -f $COMPOSE_FILE ps
    echo ""
    log_info "Health check:"
    curl -s http://localhost:$PORT/health | python3 -m json.tool 2>/dev/null || log_warn "Service not responding"
}

deploy() {
    log_env "Deploying $CONTAINER_NAME..."

    if [ -d .git ]; then
        log_info "Pulling latest code..."
        git pull
    fi

    build
    restart

    log_info "Deployment completed!"
    sleep 3
    status
}

help() {
    echo "Voice Detector Deployment Script"
    echo ""
    echo "Usage: $0 [command] [env]"
    echo ""
    echo "Environments:"
    echo "  prod      Production (default) - port 8001"
    echo "  dev       Development - port 8003"
    echo ""
    echo "Commands:"
    echo "  build     Build Docker image"
    echo "  start     Start the service"
    echo "  stop      Stop the service"
    echo "  restart   Restart the service"
    echo "  deploy    Pull latest, build, and restart"
    echo "  logs      Show service logs"
    echo "  status    Show service status"
    echo "  help      Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0 deploy prod    # Deploy to production"
    echo "  $0 deploy dev     # Deploy to development"
    echo "  $0 logs dev       # Show dev logs"
}

case "${1:-help}" in
    build)
        build
        ;;
    start)
        start
        ;;
    stop)
        stop
        ;;
    restart)
        restart
        ;;
    deploy)
        deploy
        ;;
    logs)
        logs
        ;;
    status)
        status
        ;;
    help|*)
        help
        ;;
esac
