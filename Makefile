BINARY := jabcode
CMD    := ./cmd/jabcode
WIRE_TAGS := jabcode_high_color,jabcode_bsi,jabcode_legacy,jabcode_non_iso_encode
ALL_TAGS := $(WIRE_TAGS)
CATALOG_PROOF_TAGS := jabcode_bsi,jabcatalog_equivalence
CATALOG_RUNTIME_TAG := jabcatalog_runtime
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

# go test runs every test binary from a fresh path, so the shader cache files
# the NVIDIA driver writes for them are never read again and only crowd out
# the entries the built binary uses.
test test-full: export __GL_SHADER_DISK_CACHE := 0

# Production embeds the LDPC catalogs, so the baseline suites exercise the
# user-facing startup path without a first-decode catalog sweep.
.PHONY: test
test:
	@"$(GO_TOOL)" test -count=1 ./...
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
	@"$(GO_TOOL)" test -count=1 -tags "$(CATALOG_RUNTIME_TAG)" ./...
	@"$(GO_TOOL)" test -count=1 -tags "$(WIRE_TAGS),$(CATALOG_RUNTIME_TAG)" ./...

.PHONY: clean
clean:
	@rm -f -- "$(BINARY)"
