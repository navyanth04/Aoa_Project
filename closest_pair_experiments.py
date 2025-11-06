import csv
import math 
import time
import random
import numpy as np
from tabulate import tabulate
import matplotlib.pyplot as plt


def distance(p1, p2):
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

# Brute Force Algorithm (ALG1)
def brute_force_closest_points(P):
    d_min = float('inf')
    index1, index2 = -1, -1
    n = len(P)
    for i in range(n-1):
        for j in range(i+1, n):
            d = distance(P[i], P[j])
            if d < d_min:
                d_min = d
                index1, index2 = i, j
    return index1, index2


# Divide and Conquer Closest Pair (ALG2)
def closest_pair_dc(P):
    Px = sorted(P, key=lambda p: p[0])  # sort by x
    Py = sorted(P, key=lambda p: p[1])  # sort by y
    return closest_pair_rec(Px, Py, P)

def closest_pair_rec(Px, Py, P):
    n = len(Px)
    if n <= 3:
        d_min = float('inf')
        idx1, idx2 = -1, -1
        for i in range(n-1):
            for j in range(i+1, n):
                d = distance((Px[i][0], Px[i][1]), (Px[j][0], Px[j][1]))
                if d < d_min:
                    d_min = d
                    idx1, idx2 = Px[i][2], Px[j][2]
        return idx1, idx2

    mid = n // 2
    Qx = Px[:mid]
    Rx = Px[mid:]

    x_star = Px[mid-1][0]

    Qx_set = set(p[2] for p in Qx)
    Qy, Ry = [], []
    for p in Py:
        if p[2] in Qx_set:
            Qy.append(p)
        else:
            Ry.append(p)

    q0, q1 = closest_pair_rec(Qx, Qy, P)
    r0, r1 = closest_pair_rec(Rx, Ry, P)

    d_q = distance((P[q0][0], P[q0][1]), (P[q1][0], P[q1][1]))
    d_r = distance((P[r0][0], P[r0][1]), (P[r1][0], P[r1][1]))
    delta = min(d_q, d_r)

    # Construct strip S: points with x-distance < delta
    S = [p for p in Px if abs((p[0] - x_star)) < delta]
    Sy = sorted(S, key=lambda point: point[1])

    d_min_strip = delta
    idx_strip1, idx_strip2 = -1, -1

    length_S = len(Sy)
    for i in range(length_S):
        for j in range(i+1, min(i+16, length_S)):
            d = distance((Sy[i][0], Sy[i][1]), (Sy[j][0], Sy[j][1]))
            if d < d_min_strip:
                d_min_strip = d
                idx_strip1, idx_strip2 = Sy[i][2], Sy[j][2]

    if d_min_strip < delta:
        return idx_strip1, idx_strip2
    else:
        return (q0, q1) if d_q < d_r else (r0, r1)

# Function to generate n distinct random points with indices
def generate_points(n, max_coord=32767):
    points_set = set()
    points = []
    while len(points) < n:
        x = random.randint(0, max_coord)
        y = random.randint(0, max_coord)
        if (x, y) not in points_set:
            idx = len(points)
            points.append((x, y, idx))
            points_set.add((x, y))
    return points


def run_project_experiments(start=10000, end=55000, step=5000, m=10):
    ns = list(range(start, end+1, step))
    bf_times = []
    dc_times = []
    bf_ratios = []
    dc_ratios = []

    for n in ns:
        bf_total, dc_total = 0, 0
        for _ in range(m):
            points = generate_points(n)
            points_no_idx = [(p[0], p[1]) for p in points]

            t1 = time.perf_counter()
            bf_i, bf_j = brute_force_closest_points(points_no_idx)
            t2 = time.perf_counter()
            bf_time = (t2 - t1) * 1000

            t1 = time.perf_counter()
            dc_i, dc_j = closest_pair_dc(points)
            t2 = time.perf_counter()
            dc_time = (t2 - t1) * 1000

            bf_total += bf_time
            dc_total += dc_time

        bf_avg = bf_total / m
        dc_avg = dc_total / m
        print(f"n={n}, avg Brute Force = {bf_avg:.2f} ms, avg Divide & Conquer = {dc_avg:.2f} ms")
        bf_times.append(bf_avg)
        dc_times.append(dc_avg)
        bf_ratios.append(bf_avg / (n ** 2))
        dc_ratios.append(dc_avg / (n * np.log2(n)))

    # Calculate hidden constants
    c1 = max(bf_ratios)
    c2 = max(dc_ratios)

    with open('table_alg1.csv', 'w', newline='') as f1, open('table_alg2.csv', 'w', newline='') as f2:
        writer1 = csv.writer(f1)
        writer2 = csv.writer(f2)
        writer1.writerow(['n', 'TheoreticalRT n^2', 'EmpiricalRT (ms)', 'Ratio', 'Predicted RT'])
        writer2.writerow(['n', 'TheoreticalRT nlog2n', 'EmpiricalRT (ms)', 'Ratio', 'Predicted RT'])
        for i, n in enumerate(ns):
            writer1.writerow([n, n**2, bf_times[i], bf_ratios[i], c1*n**2])
            theo_rt = int(n*np.log2(n))
            writer2.writerow([n, theo_rt, dc_times[i], dc_ratios[i], c2*theo_rt])

    # Print tables
    table_alg1 = []
    for i, n in enumerate(ns):
        theo_rt = n ** 2
        pred_rt = c1 * theo_rt
        ratio_str = f"{bf_ratios[i]:.8f}"
        table_alg1.append([n, theo_rt, f"{bf_times[i]:.2f}", ratio_str, f"{pred_rt:.2f}"])
    print("\nTable ALG1 (Brute Force):")
    print(tabulate(table_alg1, headers=["n", "TheoreticalRT", "EmpiricalRT (ms)", "Ratio", "Predicted RT"], tablefmt="grid"))
    print(f"\nHidden constant c1 for ALG1: {c1:.8f}\n")

    # Print ALG2 table with tabulate
    table_alg2 = []
    for i, n in enumerate(ns):
        theo_rt = int(n * np.log2(n))
        pred_rt = c2 * theo_rt
        ratio_str = f"{dc_ratios[i]:.8f}"
        table_alg2.append([n, theo_rt, f"{dc_times[i]:.2f}", ratio_str, f"{pred_rt:.2f}"])
    print("\nTable ALG2 (Divide and Conquer):")
    print(tabulate(table_alg2, headers=["n", "TheoreticalRT", "EmpiricalRT (ms)", "Ratio", "Predicted RT"], tablefmt="grid"))
    print(f"\nHidden constant c2 for ALG2: {c2:.8f}\n")

    # Plot graphs

    print("Plotting Empirical Running Time Comparison graph: Brute Force vs Divide & Conquer")
    plt.figure()
    plt.plot(ns, bf_times, marker='o', label='Brute Force (EmpiricalRT)')
    plt.plot(ns, dc_times, marker='o', label='Divide & Conquer (EmpiricalRT)')
    plt.xlabel('n')
    plt.ylabel('Empirical Running Time (ms)')
    plt.legend()
    plt.grid()
    plt.title('Empirical Running Time Comparison')
    plt.savefig('empirical_rt_comparison.png')

    print("Plotting Brute Force: Empirical vs Predicted Runtime graph")
    plt.figure()
    predicted_bf = [c1 * n**2 for n in ns]
    plt.plot(ns, bf_times, marker='o', label='Brute Force (EmpiricalRT)')
    plt.plot(ns, predicted_bf, marker='x', label='Brute Force (PredictedRT)')
    plt.xlabel('n')
    plt.ylabel('Running Time (ms)')
    plt.legend()
    plt.grid()
    plt.title('Brute Force: Empirical vs Predicted')
    plt.savefig('bf_emp_vs_pred.png')

    print("Plotting Divide and Conquer: Empirical vs Predicted Runtime graph")
    plt.figure()
    predicted_dc = [c2 * n * np.log2(n) for n in ns]
    plt.plot(ns, dc_times, marker='o', label='Divide & Conquer (EmpiricalRT)')
    plt.plot(ns, predicted_dc, marker='x', label='Divide & Conquer (PredictedRT)')
    plt.xlabel('n')
    plt.ylabel('Running Time (ms)')
    plt.legend()
    plt.grid()
    plt.title('Divide and Conquer: Empirical vs Predicted')
    plt.savefig('dc_emp_vs_pred.png')

    return ns, bf_times, dc_times, bf_ratios, dc_ratios, c1, c2

if __name__ == "__main__":
    run_project_experiments()



