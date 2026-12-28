---
name: mujoco-sim-cell
description: Moved. Building a simulated robot cell with the viam-labs:mujoco-sim MuJoCo module is now part of the isaac-sim plugin in Viam's agentic kit. Use when the user wants to simulate, prototype or try out a robot cell in MuJoCo with Viam, or wants a sim twin of an existing Viam machine, to send them to the skill's new home.
---

# This skill moved to Viam's agentic kit

The flow that builds a mujoco-sim cell from a prompt, with its `cell.py` script and its twin and custom-asset guides, is now in the `isaac-sim` plugin of [viamrobotics/viam-agentic-kit](https://github.com/viamrobotics/viam-agentic-kit). There it is one skill that offers a choice of simulator, Isaac Sim or MuJoCo. It is named `isaac-sim-module`, or `sim-modules` from `isaac-sim` 0.3.0.

- If that skill is available in this session, use it and stop reading here.
- If it isn't, tell the user it moved, and that they get it by adding the kit's marketplace and installing its `isaac-sim` plugin, then restarting their client. In Claude Code:

  ```sh
  claude plugin marketplace add viamrobotics/viam-agentic-kit
  claude plugin install isaac-sim@viam
  ```

  The kit's README has the commands for other clients. Once it is installed they can remove this `mujoco-sim` plugin.

Don't build a cell from memory of this skill's earlier text: it pinned a module release and geometry that the kit's copy keeps current.
