# ruff: noqa: F821
# Public observations for Stage 0. This file is executed as a PyRobot SDK policy.
capabilities = pyrobot.get_capabilities()
views = []
if capabilities.success:
    for i in range(len(capabilities.data.cameras)):
        name = capabilities.data.cameras[i].name
        views = views + [pyrobot.capture(name)]
result = {"capabilities": capabilities, "state": pyrobot.get_state("dual"), "views": views}
