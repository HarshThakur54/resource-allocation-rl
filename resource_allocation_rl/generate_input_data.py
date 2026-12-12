import csv
import html
import random
import zipfile
from pathlib import Path

def col_name(n: int) -> str:
    result = ""
    n += 1
    while n > 0:
        n, rem = divmod(n - 1, 26)
        result = chr(65 + rem) + result
    return result

def make_sheet_xml(headers: list[str], rows: list[list]) -> str:
    out = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">',
        '<sheetViews><sheetView tabSelected="1" workbookViewId="0"/></sheetViews>',
        '<sheetFormatPr defaultRowHeight="20"/>',
        '<sheetData>',
        '<row r="1" ht="26" customHeight="1">'
    ]
    for c_idx, h in enumerate(headers):
        ref = f"{col_name(c_idx)}1"
        out.append(f'<c r="{ref}" t="inlineStr" s="1"><is><t>{html.escape(str(h))}</t></is></c>')
    out.append('</row>')
    
    for r_idx, row in enumerate(rows, start=2):
        out.append(f'<row r="{r_idx}">')
        for c_idx, val in enumerate(row):
            ref = f"{col_name(c_idx)}{r_idx}"
            if val is None or val == "":
                continue
            elif isinstance(val, (int, float)) and not isinstance(val, bool):
                out.append(f'<c r="{ref}"><v>{val}</v></c>')
            else:
                out.append(f'<c r="{ref}" t="inlineStr"><is><t>{html.escape(str(val))}</t></is></c>')
        out.append('</row>')
    
    out.append('</sheetData>')
    out.append('</worksheet>')
    return "".join(out)

def create_excel_file(filename: Path, sheets_data: list[tuple[str, list[str], list[list]]]):
    content_types = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">',
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
        '<Default Extension="xml" ContentType="application/xml"/>',
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>',
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>',
    ]
    
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        '</Relationships>'
    )
    
    wb_rels = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    ]
    
    wb_xml = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">',
        '<sheets>'
    ]
    
    for idx, (name, _, _) in enumerate(sheets_data, start=1):
        content_types.append(f'<Override PartName="/xl/worksheets/sheet{idx}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>')
        wb_rels.append(f'<Relationship Id="rId{idx}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{idx}.xml"/>')
        wb_xml.append(f'<sheet name="{html.escape(name)}" sheetId="{idx}" r:id="rId{idx}"/>')
        
    styles_idx = len(sheets_data) + 1
    wb_rels.append(f'<Relationship Id="rId{styles_idx}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>')
    
    content_types.append('</Types>')
    wb_rels.append('</Relationships>')
    wb_xml.append('</sheets></workbook>')
    
    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<fonts count="2">'
        '<font><sz val="11"/><color rgb="FF000000"/><name val="Calibri"/></font>'
        '<font><b/><sz val="11"/><color rgb="FFFFFFFF"/><name val="Calibri"/></font>'
        '</fonts>'
        '<fills count="3">'
        '<fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FF1F4E79"/></patternFill></fill>'
        '</fills>'
        '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="2">'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
        '<xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" applyFill="1"/>'
        '</cellXfs>'
        '</styleSheet>'
    )
    
    with zipfile.ZipFile(filename, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", "".join(content_types))
        z.writestr("_rels/.rels", root_rels)
        z.writestr("xl/_rels/workbook.xml.rels", "".join(wb_rels))
        z.writestr("xl/workbook.xml", "".join(wb_xml))
        z.writestr("xl/styles.xml", styles_xml)
        for idx, (_, headers, rows) in enumerate(sheets_data, start=1):
            sheet_xml = make_sheet_xml(headers, rows)
            z.writestr(f"xl/worksheets/sheet{idx}.xml", sheet_xml)

def generate_traces(seed=42):
    regimes = {
        "steady": {"burst_prob": 0.08, "burst_mult": 3.0, "fail_prob": 0.0},
        "bursty": {"burst_prob": 0.20, "burst_mult": 4.0, "fail_prob": 0.0},
        "failure": {"burst_prob": 0.08, "burst_mult": 3.0, "fail_prob": 0.05},
    }
    
    trace_rows = []
    
    for regime_name, cfg in regimes.items():
        rng = random.Random(seed)
        cum_time = 0.0
        for step in range(1, 201):
            # Arrival
            interarrival = rng.expovariate(1.0)
            cum_time += interarrival
            
            # Job size
            is_burst = (rng.random() < cfg["burst_prob"])
            mult = cfg["burst_mult"] if is_burst else 1.0
            raw_job = rng.gammavariate(2.0, 1.5) * mult
            job_size = round(max(0.5, min(8.0, raw_job)), 3)
            
            # Server status
            s0_stat = "Down" if (rng.random() < cfg["fail_prob"]) else "Active"
            s1_stat = "Down" if (rng.random() < cfg["fail_prob"]) else "Active"
            s2_stat = "Down" if (rng.random() < cfg["fail_prob"]) else "Active"
            s3_stat = "Down" if (rng.random() < cfg["fail_prob"]) else "Active"
            
            trace_rows.append([
                regime_name,
                step,
                round(interarrival, 3),
                round(cum_time, 3),
                job_size,
                "YES" if is_burst else "NO",
                s0_stat,
                s1_stat,
                s2_stat,
                s3_stat
            ])
            
    return trace_rows

def main():
    root = Path(__file__).resolve().parent.parent
    
    # 1. Sheet: Input_Job_Trace
    trace_headers = [
        "Regime", "Step", "Interarrival_Time_Sec", "Cumulative_Arrival_Sec", 
        "Job_Size_Units", "Is_Burst", "Server_0_Status", "Server_1_Status", 
        "Server_2_Status", "Server_3_Status"
    ]
    trace_rows = generate_traces(seed=42)
    
    # 2. Sheet: System_Parameters
    params_headers = ["Parameter", "Input_Value", "Unit / Type", "Description"]
    params_rows = [
        ["n_servers", 4, "Servers", "Total heterogeneous processing nodes in cluster"],
        ["server_speeds", "0.8, 1.0, 1.2, 1.4", "Units / sec", "Processing rates of Server 0 to Server 3"],
        ["max_load", 60.0, "Capacity Units", "Maximum backlog queue threshold per server"],
        ["episode_steps", 200, "Decisions", "Total job allocation steps per evaluation episode"],
        ["arrival_rate", 1.0, "Jobs / sec", "Arrival rate lambda for Exponential interarrival times"],
        ["job_distribution", "Gamma(shape=2.0, scale=1.5)", "Distribution", "Stochastic distribution of base job sizes"],
        ["min_job_size", 0.5, "Units", "Lower bound clip for job computational demand"],
        ["max_job_size", 8.0, "Units", "Upper bound clip for job computational demand"],
        ["random_seed", 42, "Integer", "Base pseudo-random seed used for reproducibility"],
    ]
    
    # 3. Sheet: Workload_Regimes
    regimes_headers = ["Regime", "Burst_Probability", "Burst_Multiplier", "Failure_Probability", "Workload Description"]
    regimes_rows = [
        ["steady", "8%", "3.0x", "0%", "Normal operating workload with baseline burstiness and 100% server uptime"],
        ["bursty", "20%", "4.0x", "0%", "High peak load traffic with frequent spikes in job demand"],
        ["failure", "8%", "3.0x", "5% per step", "Unreliable infrastructure with random server downtime events"],
    ]
    
    # 4. Sheet: Reward_Formulation
    reward_headers = ["Component", "Mathematical Term", "Weight / Penalty", "Optimization Objective"]
    reward_rows = [
        ["Server Utilization", "+0.4 * utilization", "+0.40", "Maximizes active work done across servers"],
        ["Completion Delay", "-0.08 * completion_time", "-0.08", "Minimizes wait delay and execution duration"],
        ["Load Imbalance", "-1.5 * load_variance", "-1.50", "Penalizes unequal queue distribution across servers"],
        ["Server Outage Assignment", "-2.0 * invalid", "-2.00", "Heavily penalizes sending jobs to failed servers"],
        ["Server Overload", "-1.0 * overload", "-1.00", "Penalizes assigning jobs that exceed max capacity (60.0)"],
    ]
    
    # 5. Sheet: PPO_Training_Config
    training_headers = ["Hyperparameter", "Configured Value", "Description"]
    training_rows = [
        ["Algorithm", "PPO (Proximal Policy Optimization)", "Deep Reinforcement Learning Policy Gradient model"],
        ["Network Architecture", "MlpPolicy (Actor-Critic)", "Multi-layer perceptron neural network"],
        ["Total Timesteps", 50000, "Total environment interaction steps"],
        ["Learning Rate", 0.0003, "Step size for Adam optimizer"],
        ["Rollout Horizon (n_steps)", 1024, "Buffer size before performing policy updates"],
        ["Batch Size", 64, "Mini-batch size for surrogate gradient loss"],
        ["Discount Factor (gamma)", 0.98, "Discount rate for future expected rewards"],
    ]
    
    sheets_data = [
        ("Input_Job_Trace", trace_headers, trace_rows),
        ("System_Parameters", params_headers, params_rows),
        ("Workload_Regimes", regimes_headers, regimes_rows),
        ("Reward_Formulation", reward_headers, reward_rows),
        ("PPO_Training_Config", training_headers, training_rows),
    ]
    
    # Generate Excel Workbook
    excel_path = root / "input_dataset.xlsx"
    create_excel_file(excel_path, sheets_data)
    print(f"Generated Excel file: {excel_path}")
    
    # Generate CSV version of input job trace
    csv_trace_path = root / "input_dataset.csv"
    with open(csv_trace_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(trace_headers)
        writer.writerows(trace_rows)
    print(f"Generated CSV file: {csv_trace_path}")
    
    # Generate CSV version of system parameters
    csv_params_path = root / "input_parameters.csv"
    with open(csv_params_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(params_headers)
        writer.writerows(params_rows)
    print(f"Generated Parameters CSV: {csv_params_path}")

if __name__ == "__main__":
    main()
