"""
Reconstructa - IFC4 export, written by hand (no IfcOpenShell needed, like the DXF writer).

One storey per file. What goes in:
  IfcWall            one per wall piece (straight: box along its axis; curved: its outline extruded)
  IfcDoor/IfcWindow  in the gap between two wall ends (they do not cut a wall: the gap is already there)
  IfcVirtualElement  plain openings (a gap with no door or window drawn)
  IfcSpace           one per room, with the name read by OCR and the area written on the plan
  Property sets      Pset_WallCommon (IsExternal), Pset_Reconstructa* (source, AI probability, trust, checks)
  Quantities         Qto_WallBaseQuantities, Qto_SpaceBaseQuantities (computed, not read)

Heights are NOT in a floor plan: they are assumed (storey 2.80 m, doors 2.10 m, windows 0.90 + 1.20 m)
and every element says so in Pset_ReconstructaSource.AssumedHeights.

Coordinates in metres; the plan is drawn at z = 0 of the storey.
"""
import datetime, hashlib, math

_B64 = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_$'


def guid(*parts):
    """Stable IFC GlobalId (22 characters) from any text: the same plan and wall give the same ID."""
    n = int.from_bytes(hashlib.md5('|'.join(map(str, parts)).encode()).digest(), 'big')
    s = ''
    for _ in range(21):
        s = _B64[n % 64] + s; n //= 64
    return _B64[n % 4] + s


def _s(text):
    """STEP string: quotes doubled, non-ASCII as \\X2\\hhhh\\X0\\."""
    out = []
    for ch in str(text):
        if ch == "'": out.append("''")
        elif ch == '\\': out.append('\\\\')
        elif 32 <= ord(ch) < 127: out.append(ch)
        else: out.append('\\X2\\%04X\\X0\\' % ord(ch))
    return "'" + ''.join(out) + "'"


def _f(x):
    r = repr(float(round(x, 6)))
    return r if ('.' in r or 'E' in r or 'e' in r) else r + '.'


class STEP:
    def __init__(self):
        self.lines = []

    def add(self, entity, *args):
        self.lines.append(f'{entity}({",".join(args)})')
        return f'#{len(self.lines)}'

    def text(self, name, schema='IFC4'):
        now = datetime.datetime.now().strftime('%Y-%m-%dT%H:%M:%S')
        head = ['ISO-10303-21;', 'HEADER;',
                "FILE_DESCRIPTION(('ViewDefinition [ReferenceView]'),'2;1');",
                f"FILE_NAME({_s(name)},'{now}',('Reconstructa'),('Reconstructa'),'Reconstructa','Reconstructa vectorizer','');",
                f"FILE_SCHEMA(('{schema}'));", 'ENDSEC;', 'DATA;']
        body = [f'#{i + 1}={l};' for i, l in enumerate(self.lines)]
        return '\n'.join(head + body + ['ENDSEC;', 'END-ISO-10303-21;']) + '\n'


def _lst(items):
    return '(' + ','.join(items) + ')'


def export(path, plan_name, walls, doors, spaces, storey_name='Level 0', storey_height=2.8,
           door_height=2.1, window_sill=0.9, window_height=1.2):
    """walls:  dicts with id, kind ('straight'|'curved'), and either p, q (axis ends, m) + thickness (m)
               or outline [(x, y), ...] (m); plus record fields (length_m, source, ai_probability,
               trust, trust_class, connected_ends, free_ends, is_external).
       doors:  dicts with id, type ('DOOR'|'WINDOW'|'OPENING'), p, q (m), thickness (m), facade (bool).
       spaces: dicts with id, outline [(x, y)] (m), name, m2, on_plan (m2 or None), status."""
    S = STEP()
    a = S.add
    origin = a('IFCCARTESIANPOINT', '(0.,0.,0.)')
    dz = a('IFCDIRECTION', '(0.,0.,1.)'); dx = a('IFCDIRECTION', '(1.,0.,0.)')
    world = a('IFCAXIS2PLACEMENT3D', origin, dz, dx)
    ctx = a('IFCGEOMETRICREPRESENTATIONCONTEXT', '$', "'Model'", '3', '1.E-05', world, '$')
    body = a('IFCGEOMETRICREPRESENTATIONSUBCONTEXT', "'Body'", "'Model'", '*', '*', '*', '*', ctx, '$', '.MODEL_VIEW.', '$')
    units = a('IFCUNITASSIGNMENT', _lst([a('IFCSIUNIT', '*', '.LENGTHUNIT.', '$', '.METRE.'),
                                         a('IFCSIUNIT', '*', '.AREAUNIT.', '$', '.SQUARE_METRE.'),
                                         a('IFCSIUNIT', '*', '.VOLUMEUNIT.', '$', '.CUBIC_METRE.'),
                                         a('IFCSIUNIT', '*', '.PLANEANGLEUNIT.', '$', '.RADIAN.')]))
    project = a('IFCPROJECT', _s(guid(plan_name, 'project')), '$', _s(plan_name),
                _s('Reconstructed from a scanned drawing by Reconstructa'), '$', '$', '$', _lst([ctx]), units)

    def place(rel_to, x=0.0, y=0.0, z=0.0, ux=1.0, uy=0.0):
        p = a('IFCCARTESIANPOINT', f'({_f(x)},{_f(y)},{_f(z)})')
        d = a('IFCDIRECTION', f'({_f(ux)},{_f(uy)},0.)')
        ax = a('IFCAXIS2PLACEMENT3D', p, dz, d)
        return a('IFCLOCALPLACEMENT', rel_to if rel_to else '$', ax)

    site_pl = place(None); bld_pl = place(site_pl); sto_pl = place(bld_pl)
    site = a('IFCSITE', _s(guid(plan_name, 'site')), '$', "'Site'", '$', '$', site_pl, '$', '$', '.ELEMENT.', '$', '$', '$', '$', '$')
    bld = a('IFCBUILDING', _s(guid(plan_name, 'building')), '$', "'Building'", '$', '$', bld_pl, '$', '$', '.ELEMENT.', '$', '$', '$')
    sto = a('IFCBUILDINGSTOREY', _s(guid(plan_name, 'storey', storey_name)), '$', _s(storey_name), '$', '$', sto_pl, '$', '$',
            '.ELEMENT.', '0.')
    a('IFCRELAGGREGATES', _s(guid(plan_name, 'agg', 'project')), '$', '$', '$', project, _lst([site]))
    a('IFCRELAGGREGATES', _s(guid(plan_name, 'agg', 'site')), '$', '$', '$', site, _lst([bld]))
    a('IFCRELAGGREGATES', _s(guid(plan_name, 'agg', 'building')), '$', '$', '$', bld, _lst([sto]))

    def shape(solid):
        rep = a('IFCSHAPEREPRESENTATION', body, "'Body'", "'SweptSolid'", _lst([solid]))
        return a('IFCPRODUCTDEFINITIONSHAPE', '$', '$', _lst([rep]))

    def box(length, width, height):
        """Box from the local origin along local X, centred on local Y."""
        p2 = a('IFCAXIS2PLACEMENT2D', a('IFCCARTESIANPOINT', f'({_f(length / 2)},0.)'), '$')
        prof = a('IFCRECTANGLEPROFILEDEF', '.AREA.', '$', p2, _f(length), _f(width))
        return shape(a('IFCEXTRUDEDAREASOLID', prof, a('IFCAXIS2PLACEMENT3D', origin, '$', '$'), dz, _f(height)))

    def prism(outline, height):
        pts = [a('IFCCARTESIANPOINT', f'({_f(x)},{_f(y)})') for x, y in outline]
        poly = a('IFCPOLYLINE', _lst(pts + [pts[0]]))
        prof = a('IFCARBITRARYCLOSEDPROFILEDEF', '.AREA.', '$', poly)
        return shape(a('IFCEXTRUDEDAREASOLID', prof, a('IFCAXIS2PLACEMENT3D', origin, '$', '$'), dz, _f(height)))

    def value(v):
        if isinstance(v, bool): return f"IFCBOOLEAN({'.T.' if v else '.F.'})"
        if isinstance(v, int): return f'IFCINTEGER({v})'
        if isinstance(v, float): return f'IFCREAL({_f(v)})'
        return f'IFCLABEL({_s(v)})'

    rel_props = {}                                              # (pset name, frozen props) -> objects

    def pset(obj, name, props):
        """Property set on one object. Properties with value None are left out (not known)."""
        items = [(k, v) for k, v in props.items() if v is not None]
        if not items: return
        ps = a('IFCPROPERTYSET', _s(guid(plan_name, obj, name)), '$', _s(name), '$',
               _lst([a('IFCPROPERTYSINGLEVALUE', _s(k), '$', value(v), '$') for k, v in items]))
        a('IFCRELDEFINESBYPROPERTIES', _s(guid(plan_name, obj, name, 'rel')), '$', '$', '$', _lst([obj]), ps)

    def quantities(obj, name, qs):
        items = []
        for k, (kind, v) in qs.items():
            if v is None: continue
            ent = {'L': 'IFCQUANTITYLENGTH', 'A': 'IFCQUANTITYAREA'}[kind]
            items.append(a(ent, _s(k), '$', '$', _f(v), '$'))
        if not items: return
        q = a('IFCELEMENTQUANTITY', _s(guid(plan_name, obj, name)), '$', _s(name), '$', "'Reconstructa: measured on the scan'", _lst(items))
        a('IFCRELDEFINESBYPROPERTIES', _s(guid(plan_name, obj, name, 'rel')), '$', '$', '$', _lst([obj]), q)

    assumed = f'storey {storey_height:.2f} m, doors {door_height:.2f} m, windows sill {window_sill:.2f} m height {window_height:.2f} m'
    contained = []
    for w in walls:
        if w['kind'] == 'straight':
            (x0, y0), (x1, y1) = w['p'], w['q']
            L = math.hypot(x1 - x0, y1 - y0)
            pl = place(sto_pl, x0, y0, 0.0, (x1 - x0) / L, (y1 - y0) / L)
            rep = box(L, w['thickness'], storey_height)
        else:
            pl = place(sto_pl)
            rep = prism(w['outline'], storey_height)
        e = a('IFCWALL', _s(w['guid']), '$', _s(w['id']), '$', '$', pl, rep, _s(w['id']), '.NOTDEFINED.')
        contained.append(e)
        pset(e, 'Pset_WallCommon', {'IsExternal': w.get('is_external')})
        pset(e, 'Pset_ReconstructaWall', {
            'Shape': w['kind'], 'Source': w.get('source'), 'AIProbability': w.get('ai_probability'),
            'RuleAgreement': w.get('rule_agreement'), 'ConnectedEnds': w.get('connected_ends'),
            'FreeEnds': w.get('free_ends'), 'Trust': w.get('trust'), 'TrustClass': w.get('trust_class'),
            'ReviewStatus': 'PROPOSED'})
        pset(e, 'Pset_ReconstructaSource', {'SourceDrawing': plan_name, 'AssumedHeights': assumed})
        quantities(e, 'Qto_WallBaseQuantities', {'Length': ('L', w.get('length_m')), 'Width': ('L', w.get('thickness')),
                                                 'Height': ('L', storey_height)})
    def band(path, width):
        """Outline of a strip of the given width along a path (for windows that follow a curved wall)."""
        pts = [path[0]] + [p for p, q in zip(path[1:], path) if math.hypot(p[0] - q[0], p[1] - q[1]) > 0.01]
        pts = pts[::max(1, len(pts) // 40)] + ([pts[-1]] if len(pts) % max(1, len(pts) // 40) else [])
        left, right = [], []
        for i, (x, y) in enumerate(pts):
            ax, ay = pts[max(0, i - 1)]; bx, by = pts[min(len(pts) - 1, i + 1)]
            n = math.hypot(bx - ax, by - ay) or 1.0
            nx, ny = -(by - ay) / n * width / 2, (bx - ax) / n * width / 2
            left.append((x + nx, y + ny)); right.append((x - nx, y - ny))
        return left + right[::-1]

    for d in doors:
        (x0, y0), (x1, y1) = d['p'], d['q']
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 1e-6: continue
        if d['type'] == 'WINDOW' and d.get('path'):            # follows a curved wall
            e = a('IFCWINDOW', _s(d['guid']), '$', _s(d['id']), '$', '$', place(sto_pl, 0.0, 0.0, window_sill),
                  prism(band(d['path'], d['thickness']), window_height), _s(d['id']), _f(window_height), _f(L),
                  '.WINDOW.', '.NOTDEFINED.', '$')
            common = 'Pset_WindowCommon'
        elif d['type'] == 'WINDOW':
            pl = place(sto_pl, x0, y0, window_sill, (x1 - x0) / L, (y1 - y0) / L)
            e = a('IFCWINDOW', _s(d['guid']), '$', _s(d['id']), '$', '$', pl, box(L, d['thickness'], window_height), _s(d['id']),
                  _f(window_height), _f(L), '.WINDOW.', '.NOTDEFINED.', '$')
            common = 'Pset_WindowCommon'
        elif d['type'] == 'DOOR':
            pl = place(sto_pl, x0, y0, 0.0, (x1 - x0) / L, (y1 - y0) / L)
            e = a('IFCDOOR', _s(d['guid']), '$', _s(d['id']), '$', '$', pl, box(L, d['thickness'], door_height), _s(d['id']),
                  _f(door_height), _f(L), '.DOOR.', '.NOTDEFINED.', '$')
            common = 'Pset_DoorCommon'
        else:
            pl = place(sto_pl, x0, y0, 0.0, (x1 - x0) / L, (y1 - y0) / L)
            e = a('IFCVIRTUALELEMENT', _s(d['guid']), '$', _s(d['id']), _s('Opening with no door or window drawn'), '$', pl,
                  box(L, d['thickness'], door_height), _s(d['id']))
            common = None
        contained.append(e)
        if common:
            pset(e, common, {'IsExternal': d.get('facade')})      # FireRating etc.: not on old drawings, left out
        pset(e, 'Pset_ReconstructaOpening', {'Kind': d['type'], 'WidthOnPlan': round(L, 3), 'Between': d.get('between')})
        pset(e, 'Pset_ReconstructaSource', {'SourceDrawing': plan_name, 'AssumedHeights': assumed})
    if contained:
        a('IFCRELCONTAINEDINSPATIALSTRUCTURE', _s(guid(plan_name, 'contains', storey_name)), '$', '$', '$', _lst(contained), sto)

    space_objs = []
    for s in spaces:
        e = a('IFCSPACE', _s(s['guid']), '$', _s(s['id']), '$', '$', place(sto_pl), prism(s['outline'], storey_height),
              _s(s['name']) if s.get('name') else '$', '.ELEMENT.', '.INTERNAL.', '$')
        space_objs.append(e)
        pset(e, 'Pset_ReconstructaSpace', {'AreaCalculated': round(s['m2'], 2), 'AreaOnPlan': s.get('on_plan'),
                                           'AreaCheck': s.get('status'), 'NameReadByOCR': bool(s.get('name'))})
        pset(e, 'Pset_ReconstructaSource', {'SourceDrawing': plan_name, 'AssumedHeights': assumed})
        quantities(e, 'Qto_SpaceBaseQuantities', {'NetFloorArea': ('A', s['m2'])})
    if space_objs:
        a('IFCRELAGGREGATES', _s(guid(plan_name, 'agg', 'storey', storey_name)), '$', '$', '$', sto, _lst(space_objs))
    with open(path, 'w', encoding='ascii') as f:
        f.write(S.text(path.rsplit('/', 1)[-1]))
    return dict(walls=len(walls), doors=sum(d['type'] == 'DOOR' for d in doors),
                windows=sum(d['type'] == 'WINDOW' for d in doors), plain_openings=sum(d['type'] == 'OPENING' for d in doors),
                spaces=len(space_objs), entities=len(S.lines))


# ----------------------------------------------------------------- structural self-check (no IfcOpenShell here)
ARITY = {'IFCPROJECT': 9, 'IFCSITE': 14, 'IFCBUILDING': 12, 'IFCBUILDINGSTOREY': 10, 'IFCWALL': 9, 'IFCDOOR': 13,
         'IFCWINDOW': 13, 'IFCVIRTUALELEMENT': 8, 'IFCSPACE': 11, 'IFCRELAGGREGATES': 6, 'IFCRELCONTAINEDINSPATIALSTRUCTURE': 6,
         'IFCRELDEFINESBYPROPERTIES': 6, 'IFCPROPERTYSET': 5, 'IFCPROPERTYSINGLEVALUE': 4, 'IFCELEMENTQUANTITY': 6,
         'IFCQUANTITYLENGTH': 5, 'IFCQUANTITYAREA': 5, 'IFCLOCALPLACEMENT': 2, 'IFCAXIS2PLACEMENT3D': 3,
         'IFCAXIS2PLACEMENT2D': 2, 'IFCRECTANGLEPROFILEDEF': 5, 'IFCARBITRARYCLOSEDPROFILEDEF': 3, 'IFCEXTRUDEDAREASOLID': 4,
         'IFCSHAPEREPRESENTATION': 4, 'IFCPRODUCTDEFINITIONSHAPE': 3, 'IFCGEOMETRICREPRESENTATIONCONTEXT': 6,
         'IFCGEOMETRICREPRESENTATIONSUBCONTEXT': 10, 'IFCSIUNIT': 4, 'IFCUNITASSIGNMENT': 1, 'IFCPOLYLINE': 1,
         'IFCCARTESIANPOINT': 1, 'IFCDIRECTION': 1}


def _split_args(s):
    out, depth, cur, q = [], 0, '', False
    for ch in s:
        if ch == "'" : q = not q
        if not q and ch == '(':
            depth += 1
        elif not q and ch == ')':
            depth -= 1
        if not q and ch == ',' and depth == 0:
            out.append(cur); cur = ''
        else:
            cur += ch
    out.append(cur)
    return out


def check(path):
    """Every #reference exists, every entity has the number of attributes IFC4 expects,
    GlobalIds are unique and 22 characters long. Returns a list of problems (empty = fine)."""
    import re
    txt = open(path, encoding='ascii').read()
    data = txt.split('DATA;', 1)[1].rsplit('ENDSEC;', 1)[0]
    ents, problems, guids = {}, [], []
    for m in re.finditer(r'#(\d+)=([A-Z0-9]+)\((.*)\);', data):
        ents[int(m.group(1))] = (m.group(2), m.group(3))
    for i, (name, args) in ents.items():
        for r in re.findall(r"#(\d+)", re.sub(r"'[^']*'", '', args)):
            if int(r) not in ents: problems.append(f'#{i} {name}: points to missing #{r}')
        n = len(_split_args(args))
        if name in ARITY and n != ARITY[name]:
            problems.append(f'#{i} {name}: {n} attributes, IFC4 expects {ARITY[name]}')
        if name in ('IFCPROJECT', 'IFCSITE', 'IFCBUILDING', 'IFCBUILDINGSTOREY', 'IFCWALL', 'IFCDOOR', 'IFCWINDOW',
                    'IFCVIRTUALELEMENT', 'IFCSPACE', 'IFCPROPERTYSET', 'IFCELEMENTQUANTITY') or name.startswith('IFCREL'):
            g = _split_args(args)[0].strip("'")
            guids.append(g)
            if len(g) != 22 or any(c not in _B64 for c in g): problems.append(f'#{i} {name}: bad GlobalId {g}')
    dup = {g for g in guids if guids.count(g) > 1}
    if dup: problems.append(f'{len(dup)} repeated GlobalIds')
    return problems
