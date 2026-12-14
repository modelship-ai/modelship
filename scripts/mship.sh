#!/bin/bash
# The image's mship as the image's user (scripts/bin/mship runs it through entrypoint.sh). A node's start or join first
# installs the loaders MSHIP_EXTRA_LOADERS names; a bootstrap that finds them built writes nothing. A failed install
# exits the container with the bootstrap's error.
set -e
case "${1:-}" in
    start|join)
        if [ -n "${MSHIP_EXTRA_LOADERS:-}" ]; then
            /opt/uv/bin/mship bootstrap
        fi
        ;;
esac
exec /opt/uv/bin/mship "$@"
