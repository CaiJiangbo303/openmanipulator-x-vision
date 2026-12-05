V1_ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"

source "$V1_ENV_DIR/env.sh"

export CYCLONEDDS_URI="file://$V1_ENV_DIR/cyclonedds_v1.xml"
