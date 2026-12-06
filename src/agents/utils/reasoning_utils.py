import requests
from time import sleep

# Visualize PPI
def generate_string_network_image(proteins, output_file=None):
    species = 9606
    format = "image"

    hide_disconnected_nodes = 0
    net_type = "functional"

    net_flavor = "evidence"
    output_filename = None

    caller = "my_python_script"

    string_api_url = "https://string-db.org/api"
    method = "network"
    request_url = "/".join([string_api_url, format, method])

    identifiers_string = "%0d".join(proteins)

    params = {
        "identifiers": identifiers_string,
        "species": species,
        "network_type": net_type,
        "network_flavor": net_flavor,
        "hide_disconnected_nodes": hide_disconnected_nodes,
        "caller_identity": caller
    }

    try:
        response = requests.post(request_url, data=params)
        response.raise_for_status()
        if output_file is None:
            base_filename = "_".join(proteins[:3])
            if len(proteins) > 3:
                base_filename += "_etc"
            file_extension = "png" if "image" in format else format
            output_file = f"{base_filename}_species_{species}_network.{file_extension}"

        with open(output_file, 'wb') as fh:
            fh.write(response.content)

        sleep(1)

        return output_file

    except requests.exceptions.RequestException as e:
        print(f"\nError during STRING API request: {e}")
        if hasattr(e, 'response') and e.response is not None:
            pass
        return None
    except IOError as e:
        print(f"\nError writing file {output_file}: {e}")
        return None
    except Exception as e:
        print(f"\nAn unexpected error occurred: {e}")
        return None
    
def generate_string_network_image_and_link_to_webpage(proteins, output_file=None):
    image_path = generate_string_network_image(proteins, output_file)
    if not image_path:
        return None, None
    string_api_url = "https://string-db.org/api"
    method = "get_link"
    format = "json" 
    request_url = "/".join([string_api_url, format, method])

    identifiers_string = "%0d".join(proteins)
    params = {
        "identifiers": identifiers_string,
        "species": 9606,  
        "network_flavor": "evidence",
        "network_type": "functional",
        "hide_disconnected_nodes": 0,
        "required_score": 400,
        "caller_identity": "my_python_script"
    }

    try:
        response = requests.get(request_url, params=params)
        response.raise_for_status()
        web_url = response.json()[0]
        return image_path, web_url
    except requests.exceptions.RequestException as e:
        # print(f"\nError getting STRING webpage URL: {e}")
        if hasattr(e, 'response') and e.response is not None:
            print(f"Response status code: {e.response.status_code}")
            print(f"Response text: {e.response.text[:500]}...")
        return image_path, None
    except Exception as e:
        print(f"\nAn unexpected error occurred while getting webpage URL: {e}")
        return image_path, None
    
def _df_to_markdown(df, columns, renames):
    temp = df[columns].copy()
    if "p_value" in temp.columns:
        temp["p_value"] = temp["p_value"].apply(lambda x: f"{float(x):.3e}")
    if "score" in temp.columns:
        temp["score"] = temp["score"].apply(lambda x: f"{float(x):.3f}")
    temp.rename(columns=renames, inplace=True)

    header = "| " + " | ".join(temp.columns.astype(str)) + " |"
    separator = "| " + " | ".join(["---"] * len(temp.columns)) + " |"
    rows = temp.astype(str).apply(lambda row: "| " + " | ".join(row) + " |", axis=1)
    return "\n".join([header, separator] + rows.tolist())


def pathway_overview_tbl(df):
    """Markdown table for the ranked pathways / biological processes.

    Adds an explicit "Evidence Type" column so that, e.g., a Reactome pathway
    and a Gene Ontology biological process are not both labelled simply as a
    "Source" code.
    """
    # Evidence Type occupies the final column (the position the old "Source"
    # column used), so downstream index-based parsers keep working.
    columns = ["native", "name", "intersection_size", "score", "p_value", "evidence_label"]
    if "evidence_label" not in df.columns:
        columns = ["native", "name", "intersection_size", "score", "p_value", "source"]
    renames = {
        "native": "Term ID",
        "name": "Name",
        "evidence_label": "Evidence Type",
        "source": "Source",
        "p_value": "p-value",
        "intersection_size": "Associated Proteins Counts",
        "score": "Ranking Score (lower=better)",
    }
    return _df_to_markdown(df, columns, renames)


def supporting_evidence_tbl(df):
    """Grouped markdown tables for non-pathway evidence (phenotype, expression,

    disease, regulatory, molecular function, cellular component, ...). One
    sub-table per evidence group, each clearly titled.
    """
    if df is None or getattr(df, "empty", True):
        return ""
    if "group_label" not in df.columns:
        from .source_taxonomy import annotate_dataframe
        df = annotate_dataframe(df)

    columns = ["native", "name", "intersection_size", "score", "p_value", "evidence_label"]
    renames = {
        "native": "Term ID",
        "name": "Name",
        "evidence_label": "Evidence Type",
        "p_value": "p-value",
        "intersection_size": "Associated Proteins Counts",
        "score": "Ranking Score (lower=better)",
    }
    blocks = []
    for group_label in df["group_label"].drop_duplicates().tolist():
        sub = df[df["group_label"] == group_label]
        blocks.append(f"**{group_label}**\n\n" + _df_to_markdown(sub, columns, renames))
    return "\n\n".join(blocks)
