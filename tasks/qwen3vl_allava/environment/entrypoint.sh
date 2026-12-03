#!/bin/sh
set -eu
/usr/local/bin/python3 -I /opt/researchboost/no_credentials.py
/usr/local/bin/python3 -I /opt/researchboost/bootstrap.py
/usr/bin/touch /run/researchboost-ready
exec "$@"
