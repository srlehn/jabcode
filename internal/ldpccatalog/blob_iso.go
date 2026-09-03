//go:build !jabcatalog_runtime

package ldpccatalog

import _ "embed"

//go:embed iso.bin
var isoCatalog []byte
