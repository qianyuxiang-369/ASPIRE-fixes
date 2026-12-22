# cap_run_program(code=...). Uses original image coordinates.
shot = pyrobot.capture("head")
summary = None
if shot.success and shot.data.depth is not None:
    depth = shot.data.depth
    mask = np.isfinite(depth) & (depth > 0)
    n = np.count_nonzero(mask)
    summary = {
        "valid_fraction": n / depth.size if depth.size else None,
        "median_m": np.median(depth[mask]) if n else None,
    }
result = {"capture": shot, "summary": summary}
