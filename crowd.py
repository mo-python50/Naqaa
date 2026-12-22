def group_crowd(wins, flags, protect=0.2):
    groups = []
    for (s, e), flag in zip(wins, flags):
        if not flag:
            continue
        if groups and s <= groups[-1][1]:
            groups[-1][1] = max(groups[-1][1], e)
        else:
            groups.append([s, e])
    return [[round(s + protect, 2), round(e - protect, 2)]
            for s, e in groups if e - s > 2 * protect]


def cut_out(bits, groups, min_len=0.3):
    out = []
    for s, e in bits:
        pieces = [[s, e]]
        for cs, ce in groups:
            new = []
            for ps, pe in pieces:
                if ce <= ps or cs >= pe:
                    new.append([ps, pe])
                    continue
                if cs > ps:
                    new.append([ps, cs])
                if ce < pe:
                    new.append([ce, pe])
            pieces = new
        out.extend(p for p in pieces if p[1] - p[0] >= min_len)
    return out
