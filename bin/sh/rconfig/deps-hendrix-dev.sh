#!/bin/bash
set -xe

DIR=$(dirname $0)
PARENT_DIR=$DIR/../../..

uv pip compile ${PARENT_DIR}/pip/hendrix-dev-requirements.in \
    -o ${PARENT_DIR}/pip/hendrix-dev-requirements.txt \
    --index-url https://pypi.spotify.net/simple/ \
    --extra-index-url https://pypi.spotify.net/spotify/dev
uv pip install -r ${PARENT_DIR}/pip/hendrix-dev-requirements.txt \
    --index-url https://pypi.spotify.net/simple/ \
    --extra-index-url https://pypi.spotify.net/spotify/dev
