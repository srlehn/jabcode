//go:build !jabcatalog_runtime

package ldpccatalog

func catalogBytes(g Generator) []byte {
	if g == GeneratorISO {
		return isoCatalog
	}
	return lcgCatalog
}
