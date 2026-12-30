## Applying shared skills to the SDK

- Check the assignment and success conditions against **each** object's observable state.
  Identity, dimensions and free space inferred from one view can change with perspective.
  When a mask is ambiguous, try a different description or another calibrated view if available.
  Missing depth, cropped surfaces and occlusion leave regions unknown. Reconcile views in
  one frame only when the scene is unchanged. A visible box may miss hidden volume.
- Compare grasp candidates in the actual tool frame. Check approach and withdrawal clearance,
  intended contacts and opposing fingers. A command or IK solution alone cannot demonstrate a
  hold. Check the SDK Result.success before dependent calls. Use fresh evidence of object
  motion relative to the tool to distinguish retention, drift and loss.
- Check the swept tool and carried volume, surrounding objects and already completed goals.
  A path is conditional on the state and the obstacles supplied. A changed grasp or placement
  invalidates stale geometry. Check support and stability after release and after subsequent
  motion. If evidence contradicts the plan, reassess from observations before recovering.
- Compare the earliest divergence on failed and passing trials. Distinguish candidate absence,
  infeasible motion, contact and unmet predicates. Use timing to test a hypothesis, not to infer
  causality from coincidence. Compare newly solved and newly broken trials on each revision.
  The failure groups use the first failed call, contact flags or unmet goal. They are
  symptoms. The change sets list trial indices where a flag turned on or off relative
  to the previous submission. An added collision is a regression, even if scores tie.
  Evaluation evidence is for diagnosis only. Keep scene-specific measurements out of the source.
- At finish grade the SDK notes using your evidence. You may separately grade the
  named .md skills you used or flag problems with their advice. Include a reusable
  proposal only if independently testable. No full policies or layout details.
- The selected version is provisional until finish. After interruption, read history and
  any resumed sweep first. Use the remaining budget to test distinct, evidence-based changes.
