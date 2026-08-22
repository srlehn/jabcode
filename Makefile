BINARY := jabcode
CMD    := ./cmd/jabcode
# The CLI embeds the LDPC catalogs: this binary is the end product, so it takes
# the size rather than sweeping the catalogs on first decode. The library
# default is the other way round, for dependants that link it.
WIRE_TAGS := jabcode_high_color,jabcode_bsi,jabcode_legacy,jabcode_non_iso_encode
CATALOG_BLOB_TAGS := jabcode_ldpc_catalog_blob
ALL_TAGS := $(WIRE_TAGS),$(CATALOG_BLOB_TAGS)
CATALOG_PROOF_TAGS := jabcode_bsi,$(CATALOG_BLOB_TAGS),jabcatalog_equivalence
GO_TOOL := $(if $(GO),$(GO),go)
GOEXPERIMENT ?= simd

# The binary stays dynamically linked: the GPU path loads libvulkan at
# runtime through purego's dlopen, which needs the system dynamic loader.
.PHONY: all
all: build

.PHONY: build
build:
	@env CGO_ENABLED=0 GOEXPERIMENT="$(GOEXPERIMENT)" "$(GO_TOOL)" build \
		-tags "$(ALL_TAGS)" \
		-trimpath \
		-ldflags '-s -w' \
		-buildmode pie \
		-o "$(BINARY)" "$(CMD)"

# The baseline suites, wire families off and then on, both with the catalogs
# embedded. Sweeping them on first use is deterministic setup rather than
# coverage, and it costs about 42 s of the first wall and 77 s of the second.
.PHONY: test
test:
	@"$(GO_TOOL)" test -count=1 -tags "$(CATALOG_BLOB_TAGS)" ./...
	@"$(GO_TOOL)" test -count=1 -tags "$(ALL_TAGS)" ./...

# The slow catalog-coverage suite. It is `test` plus what embedding the
# catalogs leaves unproven: that the embedded artifact is byte for byte what
# the builder produces, for every generator, and the two suites that compute
# the catalogs instead, which are the only runs compiling the lazy runtime
# catalog at all. Intentionally expensive - minutes, not seconds - so it is
# release and nightly work rather than the edit loop.
.PHONY: test-full
test-full: test
	@"$(GO_TOOL)" test -count=1 -tags "$(CATALOG_PROOF_TAGS)" ./internal/ldpccatalog
	@"$(GO_TOOL)" test -count=1 ./...
	@"$(GO_TOOL)" test -count=1 -tags "$(WIRE_TAGS)" ./...

.PHONY: clean
clean:
	@rm -f -- "$(BINARY)"
