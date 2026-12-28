import re
import shutil
import zipfile
from pathlib import Path

import pandas as pd


def read_csv_any(path, **options):
    last_error = None
    for encoding in ["utf-8", "utf-8-sig", "cp1252", "latin-1"]:
        try:
            return pd.read_csv(path, encoding=encoding, **options)
        except UnicodeDecodeError as error:
            last_error = error
    if last_error is not None:
        raise last_error
    raise RuntimeError(f"Failed to read CSV: {path}")


def extract_zip(zip_path, out_folder):
    #unziping
    out_folder = Path(out_folder).resolve()
    out_folder.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(zip_path) as z:
        for item in z.infolist():
            target = (out_folder / item.filename).resolve()
            if not target.is_relative_to(out_folder):
                raise ValueError("Unsafe path: " + item.filename)
            if item.is_dir():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(item) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            count += 1
    return count


def find_geometry_files(folder):
    blades = []
    hub = []
    shroud = []
    for f in sorted(Path(folder).rglob("*.csv")):
        if re.fullmatch(r"(stator|rotor)[12]_\d+\.csv", f.name, re.IGNORECASE):
            blades.append(f)
        elif "hub" in f.name.lower():
            hub.append(f)
        elif "shroud" in f.name.lower():
            shroud.append(f)
    return blades, hub, shroud


def read_table(path):
    # read a csv file
    df = read_csv_any(path)

    
    if df.shape[1] == 1:
        df = read_csv_any(path, sep=None, engine="python")

  
    try:
        float(str(df.columns[0]))
        df = read_csv_any(path, header=None, sep=None, engine="python")
    except ValueError:
        pass
    return df


def read_blade_csv(path):
    # return a table with columns x, rtheta, r
    df = read_table(path)

    x_pos = None
    rtheta_pos = None
    r_pos = None
    for i, name in enumerate(df.columns):
        n = str(name).strip().lower()
        if "theta" in n or n.startswith("rt"):
            rtheta_pos = i
        elif n.startswith("x") or "axial" in n:
            x_pos = i
        elif n == "r" or n.startswith("r ") or n.startswith("r(") or n.startswith("r_") or "radi" in n:
            r_pos = i

    if x_pos is None or rtheta_pos is None or r_pos is None:
        # could not match the names, so use column order: x, rtheta, r
        if df.shape[1] < 3:
            raise ValueError("Need at least 3 columns in " + Path(path).name)
        x_pos, rtheta_pos, r_pos = 0, 1, 2

    out = df.iloc[:, [x_pos, rtheta_pos, r_pos]].copy()
    out.columns = ["x", "rtheta", "r"]
    return out


def load_blades(files):
    tables = []
    for f in files:
        name = f.stem.lower()
        component = "stator" if name.startswith("stator") else "rotor"
        stage = int(name.split("_")[0][-1])
        profile = int(name.split("_")[1])
        df = read_blade_csv(f)
        df["component"] = component
        df["stage"] = stage
        df["profile"] = profile
        tables.append(df)
    if len(tables) == 0:
        return pd.DataFrame(columns=["x", "rtheta", "r", "component", "stage", "profile"])
    return pd.concat(tables, ignore_index=True)


def clean_geometry(df):
    for col in ["x", "rtheta", "r"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna()
    df = df.drop_duplicates()
    df = df.sort_values(["stage", "component", "profile", "x"])
    return df.reset_index(drop=True)


def load_simple_csvs(files):
    tables = []
    for f in files:
        try:
            df = read_table(f)
        except pd.errors.EmptyDataError:
            print("empty file skipped:", f.name)
            continue

        names = [str(c).strip().lower() for c in df.columns]
        if all(n.isdigit() for n in names):
            if df.shape[1] == 2:
                names = ["x", "r"]
            elif df.shape[1] >= 3:
                names = ["x", "rtheta", "r"] + ["col" + str(i) for i in range(3, df.shape[1])]
        df.columns = names

        new_names = []
        for n in df.columns:
            if n != "x" and (n.startswith("x ") or n.startswith("x(") or n.startswith("x_") or "axial" in n):
                n = "x"
            elif n != "r" and (n.startswith("r ") or n.startswith("r(") or n.startswith("r_") or "radi" in n) and "theta" not in n:
                n = "r"
            new_names.append(n)
        df.columns = new_names
        df = df.loc[:, ~df.columns.duplicated()]
        df["source_file"] = f.name
        tables.append(df)

    if len(tables) == 0:
        return pd.DataFrame()
    return pd.concat(tables, ignore_index=True)
