# Edit config.json to tune. All knobs live there.

JULIA  ?= julia
PYTHON ?= python3
JL = $(JULIA) --project=.
CONFIG ?= config.json

.PHONY: install train plot run toy lorenz clean help

help:
	@echo "make install   Install Julia deps"
	@echo "make toy       Generate toy sinusoid CSV"
	@echo "make lorenz    Generate Lorenz attractor CSV"
	@echo "make train     Train using $(CONFIG)"
	@echo "make plot      Plot the forecast using $(CONFIG)"
	@echo "make run       train + plot"
	@echo "make clean     Remove generated forecast + plot"

install:
	$(JL) -e 'using Pkg; Pkg.instantiate()'

toy:
	$(PYTHON) scripts/gen_toy_data.py

lorenz:
	$(JL) scripts/gen_lorentz_data.jl

run: 
	$(JL) src/main.jl

clean:
	@$(JL) -e 'using JSON; c=JSON.parsefile("$(CONFIG)"); rm(c["forecast_path"]; force=true); rm(c["plot_path"]; force=true); println("cleaned")'
