<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/logo-light.svg">
    <img alt="RoboHarness — decoupled agent harness for robotic tasks" src="docs/assets/logo-light.svg" width="420">
  </picture>
</p>

A decoupled open-source framework for controlling robotic arms with natural language.

`RoboHarness` separates the AI decision-making controller from the underlying robot or simulation environment, making it easy to run manipulation tasks in simulation and transition to other simulators or physical robotic arms without rewriting the core agent.

## Features

- **Natural language manipulation** — Instruct single- or dual-arm robots to inspect scenes, locate objects, and carry out multi-step tabletop tasks.
- **Decoupled robot backend** — Swap between the built-in simulation, remote HTTP servers, or custom robot backends without modifying the controller.
- **Built-in MuJoCo simulation** — Includes ready-to-use tabletop scenes and dual-arm robot setups (ARX X5 and AgileX PiPER) out of the box.
- **Multi-model support** — Works with OpenAI, Anthropic, Google Gemini, and OpenAI-compatible model APIs.
- **Interactive control and safety** — Guide tasks live from the terminal and halt execution safely at any time.
- **Reusable skills** — Store and share plain-Markdown manipulation tips across tasks and environments.

## Quick Start

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Try the offline demo in the built-in simulation (no API key required):

```bash
python run.py --demo
```

To run with your own AI model, create `config.json` from [config.example.json](config.example.json), add your model settings, and start a session:

```bash
python run.py
```

## Documentation

Detailed guides and technical references live in `docs/`:

- [Usage Guide & Testing](docs/usage.md) — Running modes, CLI options, built-in scenes, and tests
- [Configuration Reference](docs/configuration.md) — Full `config.json` options for models, tools, and backends
- [MuJoCo Simulation Backend](sim/README.md) — Scene selection, robot models, and simulation settings
- [System Architecture](docs/architecture.md) — High-level boundaries, control flow, and safety design
- [Backend Protocol](docs/backend-protocol.md) — Connecting custom simulators or physical robots
- [Context Mechanism](docs/context-mechanism.md) — Context management and caching design

## License

RoboHarness is released under the [MIT License](LICENSE). Robot models and dependencies keep their own licenses, listed in [third-party notices](THIRD_PARTY_NOTICES.md).
