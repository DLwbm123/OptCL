#!/bin/bash
set -eo pipefail
test -r ../transfer_matrix_v169/data/domains.npy
test -r ../transfer_matrix_v169/data/partition.csv
source ../matrix_transfer_v231/start.sh
