import math
import csv
import os
import shutil
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt



# =========================
# 1) BACA DATA DARI TABEL (CSV / EXCEL)
# =========================
def read_table(path):
    """
    Membaca file CSV atau Excel (.xlsx, .xls) dengan pandas.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext in [".xlsx", ".xls"]:
        return pd.read_excel(path)
    elif ext == ".csv":
        return pd.read_csv(path)
    else:
        raise ValueError("Format file tidak didukung. Gunakan .csv atau .xlsx")


def build_graph_from_tables(node_file, edge_file):
    """
    Membaca tabel node & edge lalu membangun graf terarah berbobot.
    Tabel node:
        kolom wajib: id, lokasi
        kolom opsional: nama
    Tabel edge:
        kolom wajib: asal, tujuan, jarak, cost
    """
    G = nx.DiGraph()

    # --- Baca nodes ---
    df_nodes = read_table(node_file)
    if "id" not in df_nodes.columns or "lokasi" not in df_nodes.columns:
        raise ValueError("Tabel node harus memiliki kolom: 'id' dan 'lokasi' (opsional: 'nama').")

    for _, row in df_nodes.iterrows():
        node_id = str(row["id"])
        lokasi = str(row["lokasi"])
        nama = str(row["nama"]) if "nama" in df_nodes.columns else node_id
        G.add_node(node_id, nama=nama, lokasi=lokasi)

    # --- Baca edges ---
    df_edges = read_table(edge_file)
    for col in ["asal", "tujuan", "jarak", "cost"]:
        if col not in df_edges.columns:
            raise ValueError("Tabel edge harus memiliki kolom: 'asal', 'tujuan', 'jarak', 'cost'.")

    for _, row in df_edges.iterrows():
        u = str(row["asal"])
        v = str(row["tujuan"])
        jarak = float(row["jarak"])
        cost = float(row["cost"])

        if u not in G.nodes or v not in G.nodes:
            raise ValueError(f"Edge {u}->{v} mengacu ke node yang tidak ada di tabel node.")

        G.add_edge(u, v, jarak=jarak, cost=cost, arah="directed")

    return G


# =========================
# 2) EKSTRAK NEGATIVE CYCLE
# =========================
def extract_negative_cycle(pred, start_node, max_steps):
    """
    Ekstraksi cycle dari predecessor.
    start_node: node yang terdeteksi masih bisa diperbaiki
    max_steps: biasanya |V| agar pasti masuk cycle
    return: list node cycle dalam urutan berputar (A->B->C->A)
    """
    x = start_node
    for _ in range(max_steps):
        x = pred[x]

    cycle = [x]
    cur = pred[x]
    while cur is not None and cur != x:
        cycle.append(cur)
        cur = pred[cur]
    cycle.append(x)
    cycle.reverse()
    return cycle


# =========================
# 3) BELLMAN-FORD BALANCING (LEXICOGRAPHIC)
# =========================
def bellman_ford_lexicographic_with_cycle(G, source):
    """
    Balancing leksikografis:
      - Minimalkan total jarak dulu
      - Jika jarak sama, minimalkan total cost
    Cost boleh negatif.

    Return:
      dist[node] = (jarak_total, cost_total)
      pred[node]
      logs
      has_negative_cycle
      cycle_nodes
      cycle_total_jarak
      cycle_total_cost
    """
    dist = {node: (math.inf, math.inf) for node in G.nodes()}
    pred = {node: None for node in G.nodes()}
    dist[source] = (0.0, 0.0)

    edges = list(G.edges(data=True))
    V = len(G.nodes())
    logs = []

    def better(a, b):
        # lexicographic compare: jarak dulu, lalu cost
        return a[0] < b[0] or (a[0] == b[0] and a[1] < b[1])

    # relaksasi |V|-1 iterasi
    for i in range(V - 1):
        iter_log = {
            "iterasi": i + 1,
            "edges": [(u, v, d["jarak"], d["cost"]) for u, v, d in edges],
            "relaksasi": []
        }
        updated = False

        for (u, v, d) in edges:
            jarak_uv = d["jarak"]
            cost_uv = d["cost"]

            du = dist[u]
            dv_before = dist[v]

            if du[0] != math.inf:
                candidate = (du[0] + jarak_uv, du[1] + cost_uv)
                if better(candidate, dv_before):
                    dist[v] = candidate
                    pred[v] = u
                    updated = True
                    status = "UPDATE"
                else:
                    status = "TIDAK UPDATE"
            else:
                status = "TIDAK UPDATE"

            iter_log["relaksasi"].append({
                "edge": (u, v),
                "jarak": jarak_uv,
                "cost": cost_uv,
                "dist_u": du,
                "dist_v_sebelum": dv_before,
                "dist_v_sesudah": dist[v],
                "pred_v": pred[v],
                "status": status
            })

        logs.append(iter_log)
        if not updated:
            break

    # cek negative cycle leksikografis
    neg_edge = None
    for (u, v, d) in edges:
        du = dist[u]
        if du[0] != math.inf:
            candidate = (du[0] + d["jarak"], du[1] + d["cost"])
            if better(candidate, dist[v]):
                neg_edge = (u, v)
                break

    has_negative_cycle = neg_edge is not None
    cycle_nodes = None
    cycle_total_jarak = None
    cycle_total_cost = None

    if has_negative_cycle:
        cycle_nodes = extract_negative_cycle(pred, neg_edge[1], V)

        cycle_total_jarak = 0.0
        cycle_total_cost = 0.0
        for a, b in zip(cycle_nodes[:-1], cycle_nodes[1:]):
            ed = G[a][b]
            cycle_total_jarak += ed["jarak"]
            cycle_total_cost += ed["cost"]

    return dist, pred, logs, has_negative_cycle, cycle_nodes, cycle_total_jarak, cycle_total_cost


# =========================
# 4) EXPORT LOG KE CSV
# =========================
def export_logs_to_csv(logs, filename="log_bellman_ford.csv"):
    header = [
        "iterasi",
        "u", "v",
        "jarak", "cost",
        "dist_u_jarak", "dist_u_cost",
        "dist_v_sebelum_jarak", "dist_v_sebelum_cost",
        "dist_v_sesudah_jarak", "dist_v_sesudah_cost",
        "pred_v",
        "status"
    ]

    with open(filename, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        for it in logs:
            iterasi = it["iterasi"]
            for step in it["relaksasi"]:
                u, v = step["edge"]
                du_j, du_c = step["dist_u"]
                dvb_j, dvb_c = step["dist_v_sebelum"]
                dva_j, dva_c = step["dist_v_sesudah"]

                writer.writerow([
                    iterasi,
                    u, v,
                    step["jarak"], step["cost"],
                    du_j, du_c,
                    dvb_j, dvb_c,
                    dva_j, dva_c,
                    step["pred_v"],
                    step["status"]
                ])

    print(f"\n Log iterasi disimpan ke file: {filename}")


# =========================
# 5) REKONSTRUKSI & FORMAT PATH
# =========================
def reconstruct_path(pred, source, target):
    path = []
    cur = target
    while cur is not None:
        path.append(cur)
        cur = pred[cur]
    path.reverse()

    if not path or path[0] != source:
        return None
    return path


def format_path_with_attributes(G, path):
    parts = []
    for node in path:
        nama = G.nodes[node].get("nama", node)
        lokasi = G.nodes[node].get("lokasi", "-")
        parts.append(f"{nama} ({lokasi})")
    return " -> ".join(parts)


# =========================
# 6) VISUALISASI GRAF
# =========================
def draw_graph(G, shortest_path=None):
    """
    Visualisasi rapi pakai Graphviz dot (via pydot).
    - Node tersusun hirarkis mengikuti arah edge.
    - Label edge hanya untuk shortest path agar tidak numpuk.
    """
    # Pastikan dot ada
    dot_path = shutil.which("dot")
    if dot_path is None:
        print("[WARN] dot.exe tidak ditemukan. Fallback ke kamada_kawai_layout.")
        pos = nx.kamada_kawai_layout(G, weight="jarak", scale=4)
        layout_name = "kamada_kawai"
    else:
        try:
            pos = nx.nx_pydot.graphviz_layout(G, prog="dot")
            layout_name = "graphviz-dot"
        except Exception as e:
            print(f"[WARN] graphviz_layout gagal ({e}). Fallback ke kamada_kawai_layout.")
            pos = nx.kamada_kawai_layout(G, weight="jarak", scale=4)
            layout_name = "kamada_kawai"

    plt.figure(figsize=(20, 13))

    # label node: Nama (Lokasi)
    node_labels = {
        n: f"{G.nodes[n].get('nama', n)}\n({G.nodes[n].get('lokasi','-')})"
        for n in G.nodes()
    }

    nx.draw_networkx_nodes(G, pos, node_size=1500)
    nx.draw_networkx_labels(G, pos, labels=node_labels, font_size=7)

    # Semua edges digambar tanpa label
    nx.draw_networkx_edges(G, pos, arrowstyle="->", arrowsize=14, width=1.0)

    # Label edge hanya untuk shortest path (biar bersih)
    edge_labels = {}
    if shortest_path and len(shortest_path) > 1:
        sp_edges = list(zip(shortest_path[:-1], shortest_path[1:]))
        for u, v in sp_edges:
            d = G[u][v]
            edge_labels[(u, v)] = f"J:{d['jarak']}, C:{d['cost']}"

        nx.draw_networkx_edge_labels(
            G, pos,
            edge_labels=edge_labels,
            font_size=7,
            rotate=False,
            label_pos=0.55
        )

        # Highlight shortest path
        nx.draw_networkx_edges(
            G, pos,
            edgelist=sp_edges,
            arrowstyle="->",
            arrowsize=18,
            width=3.5
        )

    plt.title(f"Graf Rute Gudang (layout={layout_name})")
    plt.axis("off")
    plt.show()


# =========================
# 7) MAIN PROGRAM
# =========================
def main():
    print("=== Input data dari tabel (CSV/Excel seperti Excel) ===")
    node_file = input("Masukkan path file node (mis. nodes.xlsx): ").strip()
    edge_file = input("Masukkan path file edge (mis. edges.xlsx): ").strip()

    G = build_graph_from_tables(node_file, edge_file)

    print("\nNode yang tersedia:", list(G.nodes()))
    source = input("\nMasukkan simpul asal (source id, mis. A): ").strip()
    target = input("Masukkan simpul tujuan (target id, mis. C): ").strip()

    if source not in G.nodes() or target not in G.nodes():
        print("\n❌ Source/target tidak ada di graf. Periksa kolom 'id' di tabel node.")
        return

    dist, pred, logs, has_neg_cycle, cycle_nodes, cycle_J, cycle_C = \
        bellman_ford_lexicographic_with_cycle(G, source)

    print("\n==============================")
    print("HASIL BELLMAN-FORD (Balancing: jarak dulu, cost minimum)")
    print("==============================")

    export_logs_to_csv(logs, filename="log_bellman_ford.csv")

    if has_neg_cycle:
        print("⚠️ WARNING: Negative cycle terdeteksi!")
        print("Cycle (node yang berputar):")
        print(format_path_with_attributes(G, cycle_nodes))
        print(f"Total jarak pada cycle = {cycle_J}")
        print(f"Total cost pada cycle  = {cycle_C}")

        print("\nInterpretasi:")
        print("- Jalur yang masuk cycle ini dianggap sama menguntungkan,")
        print("  karena dapat memperbaiki (jarak, cost) tanpa batas.")
        print("- Biaya minimum di antara jalur jarak-terpendek menjadi tidak terdefinisi (→ -∞).")

        draw_graph(G, shortest_path=None)
        return

    path = reconstruct_path(pred, source, target)

    if path is None:
        print(f"Tidak ada rute dari {source} ke {target}.")
        draw_graph(G, shortest_path=None)
        return

    print("Rute terpendek:", format_path_with_attributes(G, path))
    print("Total jarak terpendek:", dist[target][0])
    print("Total biaya terendah (di antara jalur jarak-terpendek):", dist[target][1])

    draw_graph(G, shortest_path=path)
    print("\nSelesai.")


if __name__ == "__main__":
    main()
