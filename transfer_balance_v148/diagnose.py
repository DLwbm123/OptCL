"""Descriptive diagnostics, separate from the gate. Equal weight per stream."""
from statistics import mean
from analyze import load, save, cfg, times, avg, arms


def run():
    raw, checks, signs, _ = load()
    # Counts are exposures. The same sample can occur at both cuts and in several arms.
    events, timing, directions, changes = [], [], [], []
    for kind in ["all"] + cfg["settings"]:
        reps = [r for r in raw if kind in ("all", r["kind"])]
        for arm in arms[1:]:
            for panel in ("risk", "check", "new", "old"):
                block = [r for r in reps if r["when"]=="now" and r["arm"]==arm]
                def count(key):
                    def to_n(r):
                        text = r["kind"]=="language"
                        return ((120 if text else 150) if panel in ("risk","check") else (300 if text else 500))
                    return sum(round(r[panel+"_"+key]*to_n(r)/100) for r in block)
                events.append(dict(kind=kind, arm=arm, panel=panel,
                    risk=avg(block, panel+"_risk"), strict_lost=count("strict_lost"),
                    lost=count("lost"), won=count("won"), ties=count("tie")))
            by = [r for r in checks if r["arm"]==arm and kind in ("all", r["kind"])]
            timing.append(dict(kind=kind, arm=arm, cuts=len(by),
                fallback=sum(r["fallback"] for r in by), effective=sum(r["effective"] for r in by),
                **{k:avg(by,k) for k in ("weight","response","relative_move","risk_seconds","total_seconds")}))
        selected = [r for r in signs if kind in ("all",r["kind"])]
        directions.append(dict(kind=kind, cuts=len(selected),
            **{k:avg(selected,k) for k in list(signs[0])[5:]},
            odd_positive=sum(r["old_odd"]>1e-8 for r in selected),
            odd_loss_down=sum(r["old_ce_odd"] < -1e-8 for r in selected),
            even_worse=sum(r["new_ce_even"] > r["new_ce_random_even"] + 1e-8 for r in selected)))
        for when in times:
            for arm in arms[1:]:
                rows = [r for r in reps if r["when"]==when and r["arm"]==arm]
                # Keep early- and late-cut effects visible without treating them as replicates.
                for j in cfg["multiples"]:
                    subset = [r for r in rows if r["cut"]==j*cfg["cut"]["language" if r["kind"]=="language" else "vision"]]
                    changes.append(dict(kind=kind, when=when, arm=arm, third=j, n=len(subset),
                        **{k:avg(subset,k) for k in ("delta_old","delta_new","delta_avg","delta_old_ce","delta_new_ce")}))
    for name,data in (("events",events),("actions",timing),("directions",directions),("thirds",changes)):
        save(name,data)


if __name__ == "__main__":
    run()
