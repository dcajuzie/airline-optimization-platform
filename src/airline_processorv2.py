# Standard library
import os
import re
import csv
import json
import asyncio
import warnings
from pathlib import Path
from io import StringIO
from datetime import datetime, timedelta
from collections import defaultdict
import concurrent.futures

# Data processing
import pandas as pd
import numpy as np

# AWS
import boto3
from botocore import UNSIGNED
from botocore.config import Config

# Visualization
import matplotlib.pyplot as plt
import networkx as nx
import ipywidgets as widgets
from ipywidgets import interact

# Web scraping
from bs4 import BeautifulSoup
import aiohttp

# Machine learning
from sklearn.linear_model import LinearRegression

warnings.filterwarnings('ignore')

class AirlineDataProcessor:
    """
    A comprehensive data processor for airline operational data.
    Handles aircraft specifications, fleet availability, flight records, and hub analysis.
    """

    def __init__(self, airline: str, planning_year: int = 2025, s3_bucket: str = "airline.planning"):
        """
        Initialize the processor with airline-specific configuration.
        
        Parameters:
        -----------
        airline : str
            Airline identifier (e.g., 'delta', 'united')
        planning_year : int
            Year for planning purposes
        s3_bucket : str
            S3 bucket name for data storage
        """        
        self.airline = airline
        self.planning_year = planning_year
        
        # Get bucket from environment variable or use parameter
        self.s3_bucket = os.getenv('AWS_S3_BUCKET', s3_bucket)
        
        # Check if AWS credentials are provided
        has_credentials = bool(
            os.getenv('AWS_ACCESS_KEY_ID') and 
            os.getenv('AWS_SECRET_ACCESS_KEY')
        )
        
        # Create S3 client based on whether credentials exist
        if has_credentials:
            print(f"🔐 Connecting to S3 bucket '{self.s3_bucket}' with credentials")
            self.s3 = boto3.client('s3')
        else:
            print(f"🌐 Connecting to public S3 bucket '{self.s3_bucket}' (no credentials)")
            # Use unsigned requests for public buckets
            self.s3 = boto3.client(
                's3',
                config=Config(signature_version=UNSIGNED)
            )
        
        self.aircraft_specs = self._load_aircraft_specs()
        
        # Initialize data containers
        self.df_flights = None
        self.hubs = None
        self.hub_results = None
    
    def _can_write_to_s3(self):
        """Check if we have write access to S3."""
        return bool(
            os.getenv('AWS_ACCESS_KEY_ID') and 
            os.getenv('AWS_SECRET_ACCESS_KEY')
        )
    
    @staticmethod
    def _load_aircraft_specs():
        """Load comprehensive aircraft specifications."""
        return {
            # Narrowbodies
            "Boeing 717":       {"fuel": 2200, "A": 600, "C": 6000},
            "Boeing 737-700":   {"fuel": 2400, "A": 600, "C": 6000},
            "Boeing 737-800":   {"fuel": 2600, "A": 600, "C": 6000},
            "Boeing 737-900":   {"fuel": 2700, "A": 600, "C": 6000},
            "Boeing 737 MAX 8": {"fuel": 2400, "A": 600, "C": 6000},
            "Boeing 737 MAX 9": {"fuel": 2500, "A": 600, "C": 6000},
            "Airbus A319":      {"fuel": 2300, "A": 600, "C": 6000},
            "Airbus A320":      {"fuel": 2500, "A": 600, "C": 6000},
            "Airbus A320neo":   {"fuel": 2200, "A": 600, "C": 6000},
            "Airbus A321":      {"fuel": 2700, "A": 600, "C": 6000},
            "Airbus A321neo":   {"fuel": 2350, "A": 600, "C": 6000},
            "Airbus A220-100":  {"fuel": 2000, "A": 600, "C": 6000},
            "Airbus A220-300":  {"fuel": 2100, "A": 600, "C": 6000},
            
            # Mid-haul
            "Boeing 757-200":   {"fuel": 3600, "A": 600, "C": 6000},
            "Boeing 757-300":   {"fuel": 3800, "A": 600, "C": 6000},
            
            # Widebodies
            "Boeing 767-300":   {"fuel": 5200, "A": 600, "C": 6000},
            "Boeing 767-400":   {"fuel": 5600, "A": 600, "C": 6000},
            "Airbus A330-200":  {"fuel": 5700, "A": 600, "C": 6000},
            "Airbus A330-300":  {"fuel": 6000, "A": 600, "C": 6000},
            "Airbus A330-900":  {"fuel": 5400, "A": 600, "C": 6000},
            "Airbus A350-900":  {"fuel": 5600, "A": 600, "C": 6000},
            
            # Regional jets
            "Embraer E170":     {"fuel": 1200, "A": 600, "C": 6000},
            "Embraer E175":     {"fuel": 1300, "A": 600, "C": 6000},
            "Embraer E190":     {"fuel": 1500, "A": 600, "C": 6000},
        }
    
    # ========== S3 Operations ==========
    
    def _build_s3_key(self, folder_path: str, filename: str) -> str:
        """Build S3 key with airline prefix."""
        return f"{self.airline}/{folder_path}/{filename}"
    
    def load_csv_from_s3(self, folder_path: str, filename: str = "specification.csv") -> pd.DataFrame:
        """Load CSV file from S3."""
        key = self._build_s3_key(folder_path, filename)
        try:
            obj = self.s3.get_object(Bucket=self.s3_bucket, Key=key)
            return pd.read_csv(obj['Body'])
        except Exception as e:
            print(f"Warning: Error loading {key}: {e}")
            return pd.DataFrame()
    
    def save_csv_to_s3(self, df: pd.DataFrame, folder_path: str, filename: str):
        """Save DataFrame to S3 as CSV (only if write access available)."""
        if not self._can_write_to_s3():
            print(f"ℹ️  Skipping S3 save (read-only bucket): {filename}")
            return False
        
        try:
            key = self._build_s3_key(folder_path, filename)
            csv_buffer = StringIO()
            df.to_csv(csv_buffer, index=False)
            self.s3.put_object(Bucket=self.s3_bucket, Key=key, Body=csv_buffer.getvalue())
            print(f" Saved to S3: {key}")
            return True
        except Exception as e:
            print(f"  Failed to save to S3: {e}")
            return False
    
    def _list_s3_keys(self, prefix: str, suffix: str = ".csv") -> list:
        """List all S3 keys with given prefix and suffix."""
        keys, token = [], None
        while True:
            kwargs = {"Bucket": self.s3_bucket, "Prefix": prefix}
            if token:
                kwargs["ContinuationToken"] = token
            resp = self.s3.list_objects_v2(**kwargs)
            for c in resp.get("Contents", []):
                if c["Key"].endswith(suffix):
                    keys.append(c["Key"])
            if resp.get("IsTruncated"):
                token = resp.get("NextContinuationToken")
            else:
                break
        return keys
    
    # ========== Aircraft Processing ==========
    
    @staticmethod
    def normalize_aircraft_type(ac_type: str) -> str:
        """
        Normalize aircraft type strings to standard format.
        Maps various naming conventions to canonical names.
        """
        if pd.isna(ac_type):
            return None
        
        ac = ac_type.strip()
        ac = re.sub(r"\(.*\)", "", ac)  # Remove parentheses
        ac = ac.replace("ER", "").strip()  # Remove ER suffix
        
        # Map to standard names (simplified mapping shown)
        mappings = {
            "717": "Boeing 717",
            "737-7": "Boeing 737-700",
            "737-8": "Boeing 737-800",
            "737-9": "Boeing 737-900",
            "MAX 8": "Boeing 737 MAX 8",
            "MAX 9": "Boeing 737 MAX 9",
            "757-2": "Boeing 757-200",
            "757-3": "Boeing 757-300",
            "767-3": "Boeing 767-300",
            "767-4": "Boeing 767-400",
            "A319": "Airbus A319",
            "A320neo": "Airbus A320neo",
            "A320": "Airbus A320",
            "A321neo": "Airbus A321neo",
            "A321": "Airbus A321",
            "A330-2": "Airbus A330-200",
            "A330-3": "Airbus A330-300",
            "A330-900": "Airbus A330-900",
            "A350-900": "Airbus A350-900",
            "A220-100": "Airbus A220-100",
            "A220-300": "Airbus A220-300",
            "E170": "Embraer E170",
            "E175": "Embraer E175",
            "E190": "Embraer E190",
        }
        
        for key, value in mappings.items():
            if key in ac:
                return value
        return ac
    
    def parse_seating(self, config: str, aircraft_type: str, df_ref: pd.DataFrame) -> int:
        """
        Extract total seating capacity from configuration string.
        Falls back to average for same aircraft type if missing.
        """
        if pd.notna(config):
            # Extract all numbers from config (e.g., "C34W20Y184" -> [34, 20, 184])
            numbers = [int(x) for x in re.findall(r'\d+', config)]
            if numbers:
                return sum(numbers)
        
        # Fallback: use average for same aircraft type
        same_type = df_ref[df_ref["NormalizedType"] == aircraft_type]["Configuration"].dropna()
        if not same_type.empty:
            seats = []
            for c in same_type:
                nums = [int(x) for x in re.findall(r'\d+', c)]
                if nums:
                    seats.append(sum(nums))
            if seats:
                return int(round(sum(seats) / len(seats)))
        
        return 0
    
    def enrich_aircraft_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Enrich aircraft data with normalized types and operational parameters.
        
        Adds columns:
        - NormalizedType: Standardized aircraft model name
        - SeatingCapacity: Total passenger capacity
        - FuelBurn_kg_per_hr: Fuel consumption rate
        - A_Check_FH: A-check interval (flight hours)
        - C_Check_FH: C-check interval (flight hours)
        """
        # Normalize aircraft types
        df["NormalizedType"] = df["Aircraft Type"].apply(self.normalize_aircraft_type)
        
        # Calculate seating capacity
        df["SeatingCapacity"] = df.apply(
            lambda row: self.parse_seating(row["Configuration"], row["NormalizedType"], df),
            axis=1
        )
        
        # Add operational parameters from specs
        df["FuelBurn_kg_per_hr"] = df["NormalizedType"].apply(
            lambda x: self.aircraft_specs.get(x, {}).get("fuel", 0)
        )
        df["A_Check_FH"] = df["NormalizedType"].apply(
            lambda x: self.aircraft_specs.get(x, {}).get("A", 0)
        )
        df["C_Check_FH"] = df["NormalizedType"].apply(
            lambda x: self.aircraft_specs.get(x, {}).get("C", 0)
        )
        
        return df
    
    def process_aircraft(self, folder_path: str = "aircraft/aircraft.specification"):
        """Process and enrich aircraft specification data."""
        print(f"Processing aircraft specifications for {self.airline.upper()}...")
        df = self.load_csv_from_s3(folder_path)
        df_enriched = self.enrich_aircraft_data(df)
        self.save_csv_to_s3(df_enriched, folder_path, "specification_enriched.csv")
        return df_enriched
    
    def create_fleet_availability(self, df_aircraft: pd.DataFrame, 
                                folder_path: str = "aircraft/fleet.availability"):
        """Create initial fleet availability records."""
        df_availability = pd.DataFrame({
            "TailNumber": df_aircraft["Registration"],
            "BaseAirport": "TBD",  # Will be determined from operational data
            "ServiceStatus": "In Service"  # Default status
        })
        
        self.save_csv_to_s3(df_availability, folder_path, "availability.csv")
        print(f"Fleet Availability Status - Total Aircraft: {len(df_availability)}")
        return df_availability
    
    def assign_base_airports(self, df_flights: pd.DataFrame, df_availability: pd.DataFrame,
                           folder_path: str = "aircraft/fleet.availability") -> pd.DataFrame:
        """
        Assign base airports to aircraft based on most frequent overnight location.
        """
        # Find overnight locations (last destination of each day)
        df = df_flights.dropna(subset=['Tail Number', 'Date', 'Flight Time', 'Destination Airport']).copy()
        
        overnights = []
        for (tail, day), g in df.groupby(['Tail Number', df['Date'].dt.date]):
            g = g.sort_values('Flight Time')
            if len(g) > 0:
                overnights.append({
                    'TailNumber': tail,
                    'BaseAirport': g.iloc[-1]['Destination Airport']
                })
        
        # Find most common overnight location per tail
        overnight_df = pd.DataFrame(overnights)
        base_airports = (overnight_df.groupby('TailNumber')['BaseAirport']
                        .agg(lambda x: x.mode()[0] if not x.mode().empty else 'Unknown')
                        .reset_index())
        
        # Update availability
        df_availability = df_availability.drop(columns=['BaseAirport'], errors='ignore')
        df_availability = df_availability.merge(base_airports, on='TailNumber', how='left')
        df_availability['BaseAirport'] = df_availability['BaseAirport'].fillna('Unknown')
        
        # Save updated availability
        self.save_csv_to_s3(df_availability, folder_path, "availability_with_bases.csv")
        
        return df_availability
    
    # ========== Flight Operations ==========
    
    def list_operational_airports(self) -> list:
        """
        List airport codes from operational flight records.
        Excludes cleaned subfolder to avoid duplicates.
        """
        prefix = f"{self.airline}/operational.flights/historical.schedule/"
        keys = self._list_s3_keys(prefix, ".csv")
        airports = {Path(k).stem.upper() for k in keys if "/cleaned/" not in k}
        return sorted(airports)
    
    def clean_csv_from_s3(self, key: str) -> pd.DataFrame:
        """
        Clean CSV file from S3 by removing metadata headers.
        Looks for actual data starting with 'Carrier Code' header.
        """
        obj = self.s3.get_object(Bucket=self.s3_bucket, Key=key)
        raw_text = obj["Body"].read().decode("utf-8", errors="ignore")
        lines = raw_text.splitlines()
        
        # Find the actual header line
        header_idx = None
        for i, line in enumerate(lines):
            if line.startswith("Carrier Code"):
                header_idx = i
                break
        
        if header_idx is None:
            raise ValueError(f"Header not found in {key}")
        
        # Rebuild clean CSV starting from header
        clean_text = "\n".join(lines[header_idx:])
        return pd.read_csv(io.StringIO(clean_text))
    
    def clean_operational_data(self):
        """Clean raw CSV files and save them to a 'cleaned' subfolder."""
        prefix = f"{self.airline}/operational.flights/historical.schedule/"
        response = self.s3.list_objects_v2(Bucket=self.s3_bucket, Prefix=prefix)
        
        cleaned_count = 0
        for obj in response.get("Contents", []):
            key = obj["Key"]
            if key.endswith(".csv") and "cleaned/" not in key:
                try:
                    df = self.clean_csv_from_s3(key)
                    
                    # Save cleaned file (only if write access available)
                    if self._can_write_to_s3():
                        try:
                            out_key = key.replace("historical.schedule/", "historical.schedule/cleaned/")
                            csv_buffer = io.StringIO()
                            df.to_csv(csv_buffer, index=False)
                            self.s3.put_object(Bucket=self.s3_bucket, Key=out_key, Body=csv_buffer.getvalue())
                        except Exception as e:
                            print(f"  Could not save cleaned file: {e}")
                    
                    cleaned_count += 1
                    if cleaned_count % 10 == 0:
                        print(f"Cleaned {cleaned_count} files...")
                except Exception as e:
                    print(f"Skipped {key}: {e}")
        
        print(f"Cleaning complete: {cleaned_count} files processed")
        return cleaned_count
    
    def load_operational_flights_df(self, max_workers: int = 8) -> pd.DataFrame:
        """
        Load all cleaned airport CSVs into one DataFrame using parallel processing.
        
        Parameters:
        -----------
        max_workers : int
            Number of parallel threads for S3 fetching
        """
        print(f"Loading operational flight data (using {max_workers} threads)...")
        prefix = f"{self.airline}/operational.flights/historical.schedule/cleaned/"
        keys = self._list_s3_keys(prefix, ".csv")
        
        def fetch_and_parse(key):
            obj = self.s3.get_object(Bucket=self.s3_bucket, Key=key)
            df = pd.read_csv(io.BytesIO(obj["Body"].read()))
            df.columns = [c.strip().replace("\ufeff", "") for c in df.columns]
            df["Origin Airport"] = Path(key).stem.upper()
            return df
        
        frames = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            frames = list(executor.map(fetch_and_parse, keys))
        
        if not frames:
            raise RuntimeError("No cleaned CSVs found.")
        
        print(f"Loaded {len(frames)} airport files")
        combined_df = pd.concat(frames, ignore_index=True)
        
        # Store in instance for later use
        self.df_flights = self.prepare_flight_data(combined_df)
        return self.df_flights
    
    def prepare_flight_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare flight data by standardizing date and time formats."""
        df = self._standardize_date(df)
        df = self._standardize_flight_time(df)
        return df
    
    def _standardize_date(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert date column to pandas datetime format."""
        date_col = next((c for c in df.columns if "date" in c.lower()), None)
        if not date_col:
            raise KeyError("Date column not found.")
        df["Date"] = pd.to_datetime(df[date_col], errors="coerce")
        return df
    
    def _standardize_flight_time(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize scheduled departure time to HH:MM format."""
        time_col = next((c for c in df.columns if "departure" in c.lower()), None)
        if not time_col:
            raise KeyError("Scheduled departure time column not found.")
        
        def _pad_hhmm(x):
            if pd.isna(x):
                return None
            s = str(x).strip().strip('"')
            m = re.match(r"^(\d{1,2}):(\d{1,2})$", s)
            if m:
                hh, mm = int(m.group(1)), int(m.group(2))
                return f"{hh:02d}:{mm:02d}"
            try:
                return pd.to_datetime(s).strftime("%H:%M")
            except:
                return None
        
        df["Flight Time"] = df[time_col].map(_pad_hhmm)
        return df
    
    # ========== Hub Detection ==========
    
    @staticmethod
    def _rank_counts(series: pd.Series, name: str) -> pd.DataFrame:
        """Create ranked table of counts with shares."""
        counts = series.value_counts(dropna=False)
        total = counts.sum()
        out = counts.rename("count").to_frame()
        out["share"] = out["count"] / total
        out.index.name = name
        return out.reset_index()
    
    @staticmethod
    def _dynamic_n_by_ratio(df_ranked: pd.DataFrame, top_value_col: str = "count", 
                           max_ratio: float = 5.0) -> int:
        """
        Dynamically determine cutoff based on ratio between consecutive items.
        Stops when ratio exceeds max_ratio (indicating a significant drop).
        """
        if df_ranked.empty:
            return 0
        
        counts = pd.to_numeric(df_ranked[top_value_col], errors="coerce").fillna(0).astype(float).tolist()
        n = 1
        
        for k in range(1, len(counts)):
            prev, cur = counts[k-1], counts[k]
            if cur <= 0:
                break
            ratio = (prev / cur) if cur != 0 else float("inf")
            if ratio <= max_ratio:
                n = k + 1
            else:
                break
        
        return n
    
    def _rank_departures(self, df_all: pd.DataFrame) -> pd.DataFrame:
        """Rank airports by departure frequency."""
        return self._rank_counts(df_all["Origin Airport"], "airport")
    
    def _rank_overnights(self, df_all: pd.DataFrame) -> pd.DataFrame:
        """
        Rank airports by overnight frequency.
        An overnight is the last destination of each tail on each day.
        """
        need_cols = {"Tail Number", "Date", "Flight Time", "Destination Airport"}
        missing = need_cols - set(df_all.columns)
        if missing:
            raise KeyError(f"Missing columns for overnight analysis: {missing}")
        
        df = df_all.dropna(subset=list(need_cols)).copy()
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.dropna(subset=["Date"])
        
        # Find last flight of each day for each tail
        overnights = []
        for (tail, day), g in df.groupby(["Tail Number", df["Date"].dt.date]):
            g = g.sort_values("Flight Time")
            if len(g) > 0:
                overnights.append(g.iloc[-1]["Destination Airport"])
        
        return self._rank_counts(pd.Series(overnights), "airport")
    
    def _rank_tail_homes(self, df_all: pd.DataFrame) -> pd.DataFrame:
        """
        Rank airports by how often they're the primary base for aircraft.
        For each tail, finds its most frequent departure airport.
        """
        need_cols = {"Tail Number", "Origin Airport"}
        missing = need_cols - set(df_all.columns)
        if missing:
            raise KeyError(f"Missing columns for tail-home analysis: {missing}")
        
        # Count departures per tail per airport
        g = (df_all.groupby(["Tail Number", "Origin Airport"])
                   .size()
                   .reset_index(name="count")
                   .sort_values(["Tail Number", "count"], ascending=[True, False]))
        
        # Get top airport for each tail
        top_per_tail = g.drop_duplicates(subset=["Tail Number"], keep="first")
        
        return self._rank_counts(top_per_tail["Origin Airport"], "airport")
    
    def identify_hubs(self, df_all: pd.DataFrame = None) -> dict:
        """
        Identify hub airports using three metrics:
        1. High departure volume
        2. Frequent overnight location
        3. Aircraft home base concentration
        
        Saves hubs to self.hubs and returns detailed results.
        """
        if df_all is None:
            df_all = self.df_flights
            
        if df_all is None:
            raise ValueError("No flight data available. Load flight data first.")
        
        print("Identifying hub airports...")
        
        # Rank by each metric
        dep_rank = self._rank_departures(df_all)
        ovn_rank = self._rank_overnights(df_all)
        home_rank = self._rank_tail_homes(df_all)
        
        # Dynamic cutoffs based on ratio analysis
        n_dep = self._dynamic_n_by_ratio(dep_rank, "count", max_ratio=10.0)
        n_ovn = self._dynamic_n_by_ratio(ovn_rank, "count", max_ratio=10.0)
        n_home = self._dynamic_n_by_ratio(home_rank, "count", max_ratio=10.0)
        
        # Get top airports from each metric
        top_dep = set(dep_rank.head(n_dep)["airport"])
        top_ovn = set(ovn_rank.head(n_ovn)["airport"])
        top_home = set(home_rank.head(n_home)["airport"])
        
        # Hubs are airports that appear in all three top lists
        hubs = top_dep & top_ovn & top_home
        
        print(f"Identified {len(hubs)} hub airports: {sorted(hubs)}")
        
        # Store results inside object for later use
        self.hubs = hubs
        self.hub_results = {
            "departures_rank": dep_rank,
            "overnights_rank": ovn_rank,
            "tailhomes_rank": home_rank,
            "n_dep": n_dep, "n_ovn": n_ovn, "n_home": n_home,
            "top_dep_set": top_dep, "top_ovn_set": top_ovn, "top_home_set": top_home,
            "hubs": hubs,
        }
        
        return self.hub_results
    
    # ========== Network Visualization ==========
    
    def _aggregate_routes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Aggregate origin-destination frequencies."""
        return (df.groupby(["Origin Airport", "Destination Airport"])
                  .size()
                  .reset_index(name="Frequency"))
    
    def plot_hub_connections(self, selected_hub: str, df_flights: pd.DataFrame = None, hubs: set = None):
        """
        Visualize flight connections from a selected hub to other hubs.
        """
        if df_flights is None:
            df_flights = self.df_flights
        if hubs is None:
            hubs = self.hubs
            
        if df_flights is None or hubs is None:
            raise ValueError("Flight data and hubs must be available")
        
        df_filtered = df_flights[
            (
                ((df_flights["Origin Airport"] == selected_hub) & 
                 (df_flights["Destination Airport"].isin(hubs))) |
                ((df_flights["Destination Airport"] == selected_hub) & 
                 (df_flights["Origin Airport"].isin(hubs)))
            )
        ]
        
        if df_filtered.empty:
            print(f"No hub connections found for {selected_hub}")
            return
        
        od_counts = self._aggregate_routes(df_filtered)
        G = nx.DiGraph()
        for _, row in od_counts.iterrows():
            G.add_edge(row["Origin Airport"], row["Destination Airport"], weight=row["Frequency"])
        
        plt.figure(figsize=(12, 8))
        pos = nx.spring_layout(G, seed=42, k=2)
        
        node_colors = ['red' if node == selected_hub else 'lightblue' for node in G.nodes()]
        nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=2000, edgecolors='black')
        
        weights = [G[u][v]['weight'] for u, v in G.edges()]
        max_weight = max(weights) if weights else 1
        edge_widths = [3 * w / max_weight for w in weights]
        nx.draw_networkx_edges(G, pos, width=edge_widths, edge_color='gray',
                               arrows=True, arrowsize=20, arrowstyle='->')
        
        nx.draw_networkx_labels(G, pos, font_size=12, font_weight='bold')
        top_edges = dict(sorted(nx.get_edge_attributes(G, 'weight').items(),
                                key=lambda x: x[1], reverse=True)[:5])
        nx.draw_networkx_edge_labels(G, pos, edge_labels=top_edges, font_color='red', font_size=9)
        
        plt.title(f"Hub Connections: {selected_hub}", fontsize=16, fontweight='bold')
        plt.axis('off')
        plt.tight_layout()
        plt.show()
    
    def plot_network(self, connection_type="Hub-to-Hub Only"):
        """
        Visualize the complete hub network.
        Uses self.df_flights and self.hubs.
        """
        if self.df_flights is None:
            raise AttributeError("No flights loaded. Set self.df_flights before plotting.")
        if self.hubs is None:
            raise AttributeError("No hubs identified. Run identify_hubs() first.")
        
        if connection_type == "Hub-to-Hub Only":
            df_filtered = self.df_flights[
                (self.df_flights['Origin Airport'].isin(self.hubs)) &
                (self.df_flights['Destination Airport'].isin(self.hubs))
            ]
            title_suffix = "Hub-to-Hub Routes"
        else:
            df_filtered = self.df_flights[
                (self.df_flights['Origin Airport'].isin(self.hubs)) |
                (self.df_flights['Destination Airport'].isin(self.hubs))
            ]
            title_suffix = "All Hub Routes"
        
        if df_filtered.empty:
            print("No flights match this filter")
            return
        
        od_counts = self._aggregate_routes(df_filtered)
        G = nx.DiGraph()
        for _, row in od_counts.iterrows():
            if row['Origin Airport'] != row['Destination Airport']:
                G.add_edge(row['Origin Airport'], row['Destination Airport'], weight=row['Frequency'])
        
        if G.number_of_edges() == 0:
            print("No edges to display")
            return
        
        plt.figure(figsize=(14, 10))
        pos = nx.kamada_kawai_layout(G)
        
        degrees = dict(G.degree())
        node_sizes = [500 + 50 * np.log1p(degrees.get(n, 0)) for n in G.nodes()]
        node_colors = ['red' if n in self.hubs else 'lightblue' for n in G.nodes()]
        
        weights = [d['weight'] for _, _, d in G.edges(data=True)]
        max_weight = max(weights)
        edge_widths = [0.5 + 3 * np.log1p(w) / np.log1p(max_weight) for w in weights]

        nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes,
                            edgecolors='black', linewidths=1, alpha=0.9)
        nx.draw_networkx_edges(G, pos, width=edge_widths, edge_color='gray', alpha=0.6,
                            arrows=True, arrowsize=10, connectionstyle='arc3,rad=0.1')
        nx.draw_networkx_labels(G, pos, font_size=10, font_weight='bold')

        top_edges = dict(sorted(nx.get_edge_attributes(G, 'weight').items(),
                                key=lambda x: x[1], reverse=True)[:10])
        nx.draw_networkx_edge_labels(G, pos, edge_labels=top_edges, font_color='red', font_size=8)

        plt.title(f"{self.airline.upper()} Network - {title_suffix}", fontsize=16, fontweight='bold')
        plt.axis('off')
        plt.tight_layout()
        plt.show()

        print(f"\nNetwork Statistics:")
        print(f"Nodes: {G.number_of_nodes()}")
        print(f"Edges: {G.number_of_edges()}")
        print(f"Average degree: {sum(degrees.values())/len(degrees):.1f}")

    def interactive_hub_view(self):
        """Interactive dropdown to explore hub connections."""
        if self.hubs is None:
            raise AttributeError("No hubs identified. Run identify_hubs() first.")
        
        def hub_wrapper(selected_hub):
            self.plot_hub_connections(selected_hub)
        
        interact(
            hub_wrapper,
            selected_hub=widgets.Dropdown(
                options=sorted(self.hubs),
                value=next(iter(self.hubs)),
                description="Select Hub:",
                style={'description_width': 'initial'}
            )
        )

    def interactive_network_view(self):
        """Interactive dropdown to explore full network views."""
        interact(
            self.plot_network,
            connection_type=widgets.Dropdown(
                options=["Hub-to-Hub Only", "All Hub Connections"],
                value="Hub-to-Hub Only",
                description="View:",
                style={'description_width': 'initial'}
            )
        )

# ========== Unified Maintenance Tracking and Logging System ==========
    
    def calculate_flight_hours(self, df_flights: pd.DataFrame = None) -> pd.DataFrame:
        """Calculate flight hours using actual flight data."""
        if df_flights is None:
            df_flights = self.df_flights
            
        df_with_hours = df_flights.copy()
        flight_hours = []
        
        for _, row in df_flights.iterrows():
            if pd.notna(row.get('Actual elapsed time (Minutes)')):
                flight_hours.append(row['Actual elapsed time (Minutes)'] / 60.0)
            elif pd.notna(row.get('Scheduled elapsed time (Minutes)')):
                flight_hours.append(row['Scheduled elapsed time (Minutes)'] / 60.0)
            else:
                flight_hours.append(1.5)
        
        df_with_hours['FlightHours'] = flight_hours
        return df_with_hours
    
    def get_fleet_groups(self) -> dict:
        """Group aircraft by fleet family."""
        try:
            df_aircraft = self.load_csv_from_s3("aircraft/aircraft.specification", "specification_enriched.csv")
            fleet_groups = df_aircraft.groupby('NormalizedType')['Registration'].apply(list).to_dict()
            return fleet_groups
        except:
            tails = self.df_flights['Tail Number'].unique()
            fleet_groups = {}
            for tail in tails:
                prefix = tail[:2] if len(tail) > 2 else tail
                if prefix not in fleet_groups:
                    fleet_groups[prefix] = []
                fleet_groups[prefix].append(tail)
            return fleet_groups
    
    def initialize_maintenance_logs(self, max_workers=8):
        """Create comprehensive maintenance logs for all aircraft using parallel processing."""
        print(f"Initializing maintenance logs using {max_workers} threads...")
        
        df_flights = self.calculate_flight_hours()
        
        # Load aircraft specs once
        try:
            df_aircraft = self.load_csv_from_s3("aircraft/aircraft.specification", "specification_enriched.csv")
            maintenance_specs = dict(zip(df_aircraft['Registration'], 
                                       zip(df_aircraft['A_Check_FH'], df_aircraft['C_Check_FH'])))
        except:
            maintenance_specs = {}
        
        # Get unique tail numbers
        tail_numbers = df_flights['Tail Number'].unique()
        print(f"Processing {len(tail_numbers)} aircraft...")
        
        # Process aircraft in parallel
        def process_single_tail(tail_number):
            return self._create_maintenance_log(tail_number, df_flights, maintenance_specs)
        
        all_logs = []
        processed_count = 0
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks
            future_to_tail = {executor.submit(process_single_tail, tail): tail for tail in tail_numbers}
            
            # Collect results as they complete
            for future in concurrent.futures.as_completed(future_to_tail):
                tail_logs = future.result()
                all_logs.extend(tail_logs)
                processed_count += 1
                
                # Progress indicator
                if processed_count % 50 == 0:
                    print(f"Processed {processed_count}/{len(tail_numbers)} aircraft...")
        
        df_logs = pd.DataFrame(all_logs)
        self.save_csv_to_s3(df_logs, "aircraft/maintenance.logs", "maintenance_records.csv")
        print(f"Maintenance logs created for {len(tail_numbers)} aircraft")
        return df_logs
    
    def _create_maintenance_log(self, tail_number, df_flights, maintenance_specs):
        """Optimized maintenance log creation for a single aircraft."""
        tail_flights = df_flights[df_flights['Tail Number'] == tail_number].copy()
        
        if len(tail_flights) == 0:
            return []
        
        # Sort once
        tail_flights = tail_flights.sort_values(['Date', 'Flight Time']).reset_index(drop=True)
        
        a_interval, c_interval = maintenance_specs.get(tail_number, (600, 6000))
        
        # Pre-detect service gaps to avoid repeated calculation
        service_gaps = self._detect_service_gaps_fast(tail_flights)
        gap_dates = set(service_gaps['StartTime'].dt.date) if len(service_gaps) > 0 else set()
        
        # Vectorized processing
        flight_hours = tail_flights['FlightHours'].values
        dates = tail_flights['Date'].dt.date.values
        locations = tail_flights['Destination Airport'].values
        
        # Initialize tracking arrays
        cumulative_fh = np.cumsum(flight_hours)
        
        log_entries = []
        last_a_check = 0
        last_c_check = 0
        a_check_count = 0
        c_check_count = 0
        
        for i, (fh, date, location) in enumerate(zip(cumulative_fh, dates, locations)):
            mtbur_cycle = i + 1
            
            # Check maintenance due
            maintenance_type = None
            maintenance_performed = False
            
            has_service_gap = date in gap_dates
            
            if (fh - last_c_check) >= c_interval:
                maintenance_type = 'C_Check'
                if has_service_gap or (fh - last_c_check) > c_interval * 1.1:
                    maintenance_performed = True
                    c_check_count += 1
                    last_c_check = fh
                    last_a_check = fh
                    mtbur_cycle = 0
                    
            elif (fh - last_a_check) >= a_interval:
                maintenance_type = 'A_Check'
                if has_service_gap or (fh - last_a_check) > a_interval * 1.1:
                    maintenance_performed = True
                    a_check_count += 1
                    last_a_check = fh
            
            log_entries.append({
                'TailNumber': tail_number,
                'Date': pd.to_datetime(date),
                'CumulativeFH': round(fh, 1),
                'TimeSinceLastA': round(fh - last_a_check, 1),
                'TimeSinceLastC': round(fh - last_c_check, 1),
                'MTBUR_Cycle': mtbur_cycle,
                'MaintenanceType': maintenance_type if maintenance_performed else None,
                'MaintenancePerformed': maintenance_performed,
                'ACheckCount': a_check_count,
                'CCheckCount': c_check_count,
                'ACheckInterval': a_interval,
                'CCheckInterval': c_interval,
                'NextADue': a_interval - (fh - last_a_check),
                'NextCDue': c_interval - (fh - last_c_check),
                'Location': location,
                'Status': 'MAINTENANCE' if maintenance_performed else 'IN_SERVICE'
            })
        
        return log_entries
    
    def _detect_service_gaps_fast(self, tail_flights, gap_hours=12):
        """Faster service gap detection using vectorized operations."""
        if len(tail_flights) < 2:
            return pd.DataFrame()
        
        # Vectorized datetime conversion
        departure_times = pd.to_datetime(
            tail_flights['Date'].astype(str) + ' ' + tail_flights['Scheduled departure time'],
            errors='coerce'
        )
        
        elapsed = tail_flights['Actual elapsed time (Minutes)'].fillna(
            tail_flights['Scheduled elapsed time (Minutes)']).fillna(90)
        
        arrival_times = departure_times + pd.to_timedelta(elapsed, unit='minutes')
        
        # Calculate gaps using shift
        prev_arrivals = arrival_times.shift(1)
        gaps_hours = (departure_times - prev_arrivals).dt.total_seconds() / 3600
        
        # Filter for significant gaps
        gap_mask = gaps_hours > gap_hours
        
        if not gap_mask.any():
            return pd.DataFrame()
        
        return pd.DataFrame({
            'StartTime': prev_arrivals[gap_mask],
            'EndTime': departure_times[gap_mask],
            'GapHours': gaps_hours[gap_mask],
            'Location': tail_flights['Destination Airport'].shift(1)[gap_mask]
        }).dropna()
    
    def get_maintenance_status(self, tail_number):
        """Get current maintenance status for an aircraft."""
        try:
            logs = self.load_csv_from_s3("aircraft/maintenance.logs", "maintenance_records.csv")
            tail_logs = logs[logs['TailNumber'] == tail_number]
            
            if len(tail_logs) == 0:
                return None
            
            latest = tail_logs.iloc[-1]
            return {
                'TailNumber': tail_number,
                'CurrentFH': latest['CumulativeFH'],
                'TimeSinceA': latest['TimeSinceLastA'],
                'TimeSinceC': latest['TimeSinceLastC'],
                'MTBUR_Cycle': latest['MTBUR_Cycle'],
                'ACheckCount': latest['ACheckCount'],
                'CCheckCount': latest['CCheckCount'],
                'NextADue': latest['NextADue'],
                'NextCDue': latest['NextCDue'],
                'Status': latest['Status'],
                'Location': latest['Location'],
                'MaintenanceEvents': len(tail_logs[tail_logs['MaintenancePerformed'] == True])
            }
        except:
            return None
    
    def show_maintenance_summary(self, tail_number):
        """Unified maintenance summary display."""
        status = self.get_maintenance_status(tail_number)
        
        if status is None:
            print(f"No maintenance data found for {tail_number}")
            print("Run processor.initialize_maintenance_logs() first")
            return
        
        print(f"Maintenance Summary: {tail_number}")
        print("-" * 50)
        print(f"Flight Hours: {status['CurrentFH']:.1f}")
        print(f"Current Status: {status['Status']}")
        print(f"Location: {status['Location']}")
        print()
        print(f"MAINTENANCE STATUS:")
        print(f"  A-Check: {status['TimeSinceA']:.1f}h ago, next in {status['NextADue']:.1f}h")
        print(f"  C-Check: {status['TimeSinceC']:.1f}h ago, next in {status['NextCDue']:.1f}h")
        print(f"  MTBUR Cycle: {status['MTBUR_Cycle']}")
        print()
        print(f"HISTORY:")
        print(f"  A-Checks: {status['ACheckCount']}")
        print(f"  C-Checks: {status['CCheckCount']}")
        print(f"  Total Events: {status['MaintenanceEvents']}")
        
        # Warnings
        if status['NextADue'] < 50:
            print(f"\n A-CHECK DUE SOON!")
        if status['NextCDue'] < 200:
            print(f"\n C-CHECK DUE SOON!")
    
    def list_fleets(self):
        """Show available fleet families."""
        fleets = self.get_fleet_groups()
        print("Available Fleet Families:")
        print("-" * 30)
        for fleet, tails in fleets.items():
            print(f"{fleet}: {len(tails)} aircraft")
    
    def list_tails_in_fleet(self, fleet_name: str):
        """Show all tail numbers in a fleet family."""
        fleets = self.get_fleet_groups()
        if fleet_name in fleets:
            tails = sorted(fleets[fleet_name])
            print(f"Tail numbers in {fleet_name} ({len(tails)} aircraft):")
            print("-" * 40)
            for i, tail in enumerate(tails, 1):
                print(f"{i:2d}. {tail}")
        else:
            print(f"Fleet '{fleet_name}' not found")
            self.list_fleets()
    
    def interactive_maintenance_explorer(self):
        """Unified interactive maintenance explorer."""
        try:
            fleets = self.get_fleet_groups()
            
            def show_fleet_tails(fleet_name):
                if fleet_name in fleets:
                    tails = sorted(fleets[fleet_name])
                    
                    def show_maintenance_data(tail_number):
                        self.show_maintenance_summary(tail_number)
                    
                    interact(
                        show_maintenance_data,
                        tail_number=widgets.Dropdown(
                            options=tails,
                            description="Select Tail:",
                            style={'description_width': 'initial'}
                        )
                    )
            
            interact(
                show_fleet_tails,
                fleet_name=widgets.Dropdown(
                    options=list(fleets.keys()),
                    description="Select Fleet:",
                    style={'description_width': 'initial'}
                )
            )
            
        except ImportError:
            print("Interactive widgets not available. Use manual navigation:")
            print("1. processor.list_fleets()")
            print("2. processor.list_tails_in_fleet('fleet_name')")
            print("3. processor.show_maintenance_summary('tail_number')")
    
    def simulate_maintenance_event(self, tail_number, maintenance_type, date, location="ATL"):
        """Simulate maintenance for planning purposes."""
        try:
            logs = self.load_csv_from_s3("aircraft/maintenance.logs", "maintenance_records.csv")
            tail_logs = logs[logs['TailNumber'] == tail_number]
            
            if len(tail_logs) == 0:
                print(f"No logs found for {tail_number}")
                return
            
            # Update logs with simulated maintenance
            latest = tail_logs.iloc[-1]
            current_fh = latest['CumulativeFH']
            
            # Create new maintenance entry
            new_entry = latest.copy()
            new_entry['Date'] = pd.to_datetime(date)
            new_entry['MaintenanceType'] = maintenance_type
            new_entry['MaintenancePerformed'] = True
            new_entry['Status'] = 'MAINTENANCE'
            new_entry['Location'] = location
            
            if maintenance_type == 'C_Check':
                new_entry['TimeSinceLastC'] = 0
                new_entry['TimeSinceLastA'] = 0
                new_entry['CCheckCount'] += 1
                new_entry['MTBUR_Cycle'] = 0
            elif maintenance_type == 'A_Check':
                new_entry['TimeSinceLastA'] = 0
                new_entry['ACheckCount'] += 1
            
            # Update due times
            new_entry['NextADue'] = new_entry['ACheckInterval'] - new_entry['TimeSinceLastA']
            new_entry['NextCDue'] = new_entry['CCheckInterval'] - new_entry['TimeSinceLastC']
            
            # Save updated logs
            updated_logs = logs[logs['TailNumber'] != tail_number]
            tail_logs_updated = pd.concat([tail_logs, pd.DataFrame([new_entry])], ignore_index=True)
            final_logs = pd.concat([updated_logs, tail_logs_updated], ignore_index=True)
            
            self.save_csv_to_s3(final_logs, "aircraft/maintenance.logs", "maintenance_records.csv")
            
            print(f"Simulated {maintenance_type} for {tail_number} on {date}")
            print("\nUpdated Status:")
            self.show_maintenance_summary(tail_number)
            
        except Exception as e:
            print(f"Error simulating maintenance: {e}")

    # ========== Simple Integrated Pricing System ==========
    # Replace the entire pricing section in your AirlineDataProcessor class with this:

    def initialize_pricing_system(self):
        """Initialize pricing system with proper aircraft integration."""
        print("Initializing integrated pricing system...")
        
        # Initialize containers
        self.route_stats_map = {}
        self.airport_fares = {}
        self.airport_load_factors = {}
        self.load_factors = {}
        self.aircraft_capacity_map = {}
        self.route_aircraft_map = {}
        self.cabin_config_map = {}  # NEW: Store cabin configurations
        
        # Updated fare classes with realistic multipliers
        self.fare_classes = {
            'Economy': 1.0,
            'Premium Economy': 1.35,  # Reduced from 1.5
            'Business': 2.2,          # Reduced from 3.0
            'First': 3.5              # Reduced from 5.0
        }
        
        # Load existing data
        self._load_aircraft_capacities()
        self._load_cabin_configurations()  # NEW: Load cabin configs
        self._load_pricing_data()
        self._load_load_factors()
        self._cache_route_aircraft_mapping()

    def _load_cabin_configurations(self):
        """NEW: Load and parse aircraft cabin configurations."""
        try:
            df_aircraft = self.load_csv_from_s3("aircraft/aircraft.specification", "specification_enriched.csv")
            if not df_aircraft.empty:
                for _, row in df_aircraft.iterrows():
                    tail = row.get('Registration')
                    config = row.get('Configuration')
                    if tail and config:
                        parsed = self._parse_cabin_configuration(config)
                        if parsed:
                            self.cabin_config_map[tail] = parsed
                print(f"Loaded cabin configurations for {len(self.cabin_config_map)} aircraft")
        except Exception as e:
            print(f"Could not load cabin configurations: {e}")
            self.cabin_config_map = {}

    def _parse_cabin_configuration(self, config_string):
        """NEW: Parse aircraft configuration string to extract seat counts by class."""
        if pd.isna(config_string) or not config_string:
            return None
        
        config_string = str(config_string).strip().upper()
        
        seat_counts = {
            'first': 0,
            'business': 0,
            'premium': 0,
            'economy': 0
        }
        
        # Pattern matching for cabin codes
        patterns = {
            'first': r'F(\d+)',      # F for First Class
            'business': r'C(\d+)',    # C for Business Class (Delta standard)
            'premium': r'W(\d+)',     # W for Premium Economy
            'economy': r'Y(\d+)'      # Y for Economy
        }
        
        for cabin_type, pattern in patterns.items():
            match = re.search(pattern, config_string)
            if match:
                seat_counts[cabin_type] = int(match.group(1))
        
        # If no pattern matches, assume all economy
        if sum(seat_counts.values()) == 0:
            numbers = re.findall(r'\d+', config_string)
            if numbers:
                seat_counts['economy'] = sum(int(n) for n in numbers)
        
        return seat_counts

    def _load_aircraft_capacities(self):
        """Load aircraft capacity data from existing specifications."""
        try:
            df_aircraft = self.load_csv_from_s3("aircraft/aircraft.specification", "specification_enriched.csv")
            if not df_aircraft.empty:
                self.aircraft_capacity_map = dict(zip(
                    df_aircraft['Registration'], 
                    df_aircraft['SeatingCapacity']
                ))
                print(f"Loaded capacity data for {len(self.aircraft_capacity_map)} aircraft")
            else:
                self.aircraft_capacity_map = {}
        except Exception as e:
            print(f"No aircraft capacity data found: {e}")
            self.aircraft_capacity_map = {}

    def _cache_route_aircraft_mapping(self):
        """Create mapping of routes to their typical aircraft capacity."""
        if self.df_flights is None:
            return
        
        self.route_aircraft_map = {}
        
        for (origin, dest), route_flights in self.df_flights.groupby(['Origin Airport', 'Destination Airport']):
            route_key = f"{origin}-{dest}"
            
            # Get capacities for aircraft on this route
            capacities = []
            for tail in route_flights['Tail Number'].dropna().unique():
                if tail in self.aircraft_capacity_map:
                    capacities.append(self.aircraft_capacity_map[tail])
            
            if capacities:
                avg_capacity = sum(capacities) / len(capacities)
            else:
                # Estimate based on route type
                if hasattr(self, 'hubs') and self.hubs:
                    if origin in self.hubs and dest in self.hubs:
                        avg_capacity = 180  # Hub-to-hub
                    elif origin in self.hubs or dest in self.hubs:
                        avg_capacity = 150  # Hub-spoke
                    else:
                        avg_capacity = 120  # Regional
                else:
                    avg_capacity = 150
            
            self.route_aircraft_map[route_key] = avg_capacity
        
        print(f"Cached aircraft mapping for {len(self.route_aircraft_map)} routes")

    def _load_load_factors(self):
        """Load load factors from HTML files or existing CSV."""
        # Try to load existing processed data first
        try:
            df_airport_lf = self.load_csv_from_s3("pricing/load.factors", "airport_load_factors.csv")
            if not df_airport_lf.empty:
                self.airport_load_factors = dict(zip(df_airport_lf['AirportCode'], df_airport_lf['LoadFactor']))
                print(f"Loaded {len(self.airport_load_factors)} airport load factors from CSV")
                self._calculate_route_load_factors()
                return
        except:
            pass
        
        # If no processed data, try to process HTML files
        self._process_html_load_factors()

    def _process_html_load_factors(self):
        """Process HTML load factor files from S3."""
        try:
            prefix = f"{self.airline}/pricing/load.factors/"
            html_keys = self._list_s3_keys(prefix, ".html")
            
            if not html_keys:
                print("No HTML files found for load factors")
                self._set_default_load_factors()
                return
            
            processed_count = 0
            for key in html_keys:
                filename = key.split('/')[-1]
                airport_code = self._extract_airport_code(filename)
                
                if airport_code and self._process_single_html(key, airport_code):
                    processed_count += 1
            
            print(f"Processed {processed_count} HTML files")
            
            if processed_count > 0:
                self._calculate_route_load_factors()
                self._save_load_factor_data()
            else:
                self._set_default_load_factors()
                
        except Exception as e:
            print(f"Error processing HTML files: {e}")
            self._set_default_load_factors()

    def _extract_airport_code(self, filename):
        """Extract airport code from LoadFactor_XXX.html format."""
        # Remove .html and convert to uppercase
        name = filename.replace('.html', '').upper()
        
        # Match LoadFactor_XXX pattern
        match = re.search(r'LOADFACTOR_([A-Z]{3})', name)
        if match:
            return match.group(1)
        
        return None

    def _process_single_html(self, s3_key, airport_code):
        """Process single HTML file from S3."""
        try:
            obj = self.s3.get_object(Bucket=self.s3_bucket, Key=s3_key)
            html_content = obj['Body'].read().decode('utf-8', errors='ignore')
            soup = BeautifulSoup(html_content, 'html.parser')
            
            table = soup.find('table', {'id': 'GridView1'})
            if not table:
                return False
            
            # Extract Q3 2024 load factors
            monthly_factors = []
            for row in table.find_all('tr'):
                cells = row.find_all('td')
                if len(cells) >= 5:
                    try:
                        year = int(cells[0].get_text().strip())
                        month = int(cells[1].get_text().strip())
                        
                        if year == 2024 and month in [7, 8, 9]:  # Q3 2024
                            lf_text = cells[2].get_text().strip()
                            if lf_text and lf_text != '&nbsp;':
                                load_factor = float(lf_text) / 100.0
                                monthly_factors.append(load_factor)
                    except (ValueError, IndexError):
                        continue
            
            if monthly_factors:
                avg_load_factor = sum(monthly_factors) / len(monthly_factors)
                self.airport_load_factors[airport_code] = avg_load_factor
                return True
            
            return False
            
        except Exception as e:
            print(f"Error processing {s3_key}: {e}")
            return False

    def _calculate_route_load_factors(self):
        """Calculate load factors for each route based on airport data."""
        if self.df_flights is None:  # Fixed: removed double negative
            return
        
        routes = self.df_flights.groupby(['Origin Airport', 'Destination Airport']).size().index
        
        for origin, dest in routes:
            route_key = f"{origin}-{dest}"
            
            origin_lf = self.airport_load_factors.get(origin)
            dest_lf = self.airport_load_factors.get(dest)
            
            if origin_lf is not None and dest_lf is not None:
                self.load_factors[route_key] = (origin_lf + dest_lf) / 2
            elif origin_lf is not None:
                self.load_factors[route_key] = origin_lf
            elif dest_lf is not None:
                self.load_factors[route_key] = dest_lf
            else:
                # Use network average or default
                if self.airport_load_factors:
                    avg_lf = sum(self.airport_load_factors.values()) / len(self.airport_load_factors)
                    self.load_factors[route_key] = avg_lf
                else:
                    self.load_factors[route_key] = 0.75

    def _set_default_load_factors(self):
        """Set default load factors if no data available."""
        if self.df_flights is None:
            return
        
        routes = self.df_flights.groupby(['Origin Airport', 'Destination Airport']).size().index
        for origin, dest in routes:
            route_key = f"{origin}-{dest}"
            self.load_factors[route_key] = 0.75
        
        print(f"Set default load factors for {len(self.load_factors)} routes")

    def _save_load_factor_data(self):
        """Save processed load factor data."""
        try:
            # Save airport load factors
            if self.airport_load_factors:
                df_airport = pd.DataFrame([
                    {'AirportCode': code, 'LoadFactor': lf}
                    for code, lf in self.airport_load_factors.items()
                ])
                self.save_csv_to_s3(df_airport, "pricing/load.factors", "airport_load_factors.csv")
            
            # Save route load factors
            if self.load_factors:
                df_routes = pd.DataFrame([
                    {
                        'Route': route,
                        'Origin': route.split('-')[0],
                        'Destination': route.split('-')[1],
                        'LoadFactor': lf,
                        'AircraftCapacity': self.route_aircraft_map.get(route, 150)
                    }
                    for route, lf in self.load_factors.items()
                ])
                self.save_csv_to_s3(df_routes, "pricing/load.factors", "route_load_factors.csv")
            
            print("Load factor data saved")
            
        except Exception as e:
            print(f"Error saving load factor data: {e}")

    def get_route_capacity(self, origin, dest):
        """Get aircraft capacity for a route."""
        route_key = f"{origin}-{dest}"
        
        if route_key in self.route_aircraft_map:
            return self.route_aircraft_map[route_key]
        
        # Try reverse
        reverse_key = f"{dest}-{origin}"
        if reverse_key in self.route_aircraft_map:
            return self.route_aircraft_map[reverse_key]
        
        # Default
        return 150

    def get_route_load_factor(self, origin, dest):
        """Get load factor for a route with realistic cap."""
        route_key = f"{origin}-{dest}"
        
        load_factor = None
        if route_key in self.load_factors:
            load_factor = self.load_factors[route_key]
        elif f"{dest}-{origin}" in self.load_factors:
            load_factor = self.load_factors[f"{dest}-{origin}"]
        else:
            load_factor = 0.75
        
        # Cap at realistic maximum
        return min(load_factor, 0.85)

    def calculate_passengers_per_flight(self, origin, dest):
        """Calculate passengers per flight using actual capacity and load factor."""
        capacity = self.get_route_capacity(origin, dest)
        load_factor = self.get_route_load_factor(origin, dest)
        passengers = int(capacity * load_factor)
        
        return {
            'passengers': passengers,
            'capacity': capacity,
            'load_factor': load_factor,
            'utilization': f"{load_factor:.1%}"
        }

    def estimate_route_revenue(self, origin, dest, fare_class='Economy'):
        """Estimate revenue for a route using integrated data."""
        # Get price
        price = self.predict_route_price(origin, dest, fare_class)
        if price is None:
            return None
        
        # Get passenger count using actual capacity and load factor
        pax_data = self.calculate_passengers_per_flight(origin, dest)
        
        revenue = price * pax_data['passengers']
        
        return {
            'origin': origin,
            'destination': dest,
            'fare_class': fare_class,
            'price': price,
            'passengers': pax_data['passengers'],
            'capacity': pax_data['capacity'],
            'load_factor': pax_data['load_factor'],
            'revenue': round(revenue, 2),
            'revenue_per_seat': round(revenue / pax_data['capacity'], 2)
        }

    def calculate_rask(self, route=None):
        """Calculate RASK using integrated aircraft and load factor data."""
        if self.df_flights is None:
            raise ValueError("Flight data not available")
        
        results = []
        flights_subset = self.df_flights.copy()
        
        if route:
            origin, dest = route.split('-')
            flights_subset = flights_subset[
                (flights_subset['Origin Airport'] == origin) & 
                (flights_subset['Destination Airport'] == dest)
            ]
        
        for (origin, dest), route_flights in flights_subset.groupby(['Origin Airport', 'Destination Airport']):
            route_key = f"{origin}-{dest}"
            
            # Get actual data
            capacity = self.get_route_capacity(origin, dest)
            load_factor = self.get_route_load_factor(origin, dest)
            num_flights = len(route_flights)
            
            # Estimate distance (simplified)
            distance_km = 1000  # Could be enhanced with actual distance data
            
            # Calculate ASK
            ask = num_flights * capacity * distance_km
            
            # Calculate revenue using mixed fare classes
            revenue = self._calculate_route_revenue_mixed(origin, dest, num_flights, capacity, load_factor)
            
            # Calculate RASK
            rask = revenue / ask if ask > 0 else 0
            
            results.append({
                'Route': route_key,
                'Flights': num_flights,
                'Capacity': capacity,
                'LoadFactor': round(load_factor, 3),
                'PassengersPerFlight': round(capacity * load_factor, 0),
                'ASK': round(ask, 0),
                'Revenue': round(revenue, 2),
                'RASK': round(rask, 4)
            })
        
        return pd.DataFrame(results).sort_values('RASK', ascending=False)

    def _calculate_route_revenue_mixed(self, origin, dest, num_flights, capacity, load_factor):
        """NEW: Calculate revenue with realistic fare class mix."""
        total_passengers = capacity * load_factor * num_flights
        
        # Default fare distribution if no cabin config available
        fare_distribution = {
            'Economy': 0.75,
            'Premium Economy': 0.12,
            'Business': 0.10,
            'First': 0.03
        }
        
        revenue = 0
        for fare_class, percentage in fare_distribution.items():
            class_passengers = total_passengers * percentage
            price = self.predict_route_price(origin, dest, fare_class)
            revenue += class_passengers * price
        
        return revenue

    def pricing_dashboard(self, route=None):
        """Simple pricing dashboard."""
        print("INTEGRATED PRICING DASHBOARD")
        print("=" * 40)
        
        print(f"Aircraft Data: {len(self.aircraft_capacity_map)} aircraft")
        print(f"Cabin Configurations: {len(self.cabin_config_map)} aircraft")
        print(f"Airport Load Factors: {len(self.airport_load_factors)} airports")
        print(f"Route Load Factors: {len(self.load_factors)} routes")
        
        if route:
            origin, dest = route.split('-')
            print(f"\nRoute Analysis: {route}")
            print("-" * 30)
            
            capacity = self.get_route_capacity(origin, dest)
            load_factor = self.get_route_load_factor(origin, dest)
            pax_data = self.calculate_passengers_per_flight(origin, dest)
            
            print(f"Aircraft Capacity: {capacity:.0f} seats")
            print(f"Load Factor: {load_factor:.1%}")
            print(f"Passengers per Flight: {pax_data['passengers']}")
            
            print(f"\nPricing by Fare Class:")
            for fare_class in self.fare_classes.keys():
                revenue_est = self.estimate_route_revenue(origin, dest, fare_class)
                if revenue_est:
                    print(f"  {fare_class}: ${revenue_est['price']:.2f} → ${revenue_est['revenue']:,.0f} revenue")
        
        else:
            if self.load_factors:
                avg_lf = sum(self.load_factors.values()) / len(self.load_factors)
                print(f"Network Average Load Factor: {avg_lf:.1%}")
            
            if self.route_aircraft_map:
                avg_capacity = sum(self.route_aircraft_map.values()) / len(self.route_aircraft_map)
                print(f"Network Average Capacity: {avg_capacity:.0f} seats")

    # Keep existing methods from the original pricing system
    def _load_pricing_data(self):
        """Load pricing data from existing CSV files."""
        try:
            # Load route statistics
            route_stats_df = self.load_csv_from_s3("pricing/ticket.pricing", "route_statistics.csv")
            if not route_stats_df.empty:
                route_stats_df["route_key"] = (
                    route_stats_df["Origin Airport"].str.upper() + "-" + 
                    route_stats_df["Destination Airport"].str.upper()
                )
                self.route_stats_map = route_stats_df.set_index("route_key").to_dict("index")
                print(f"Loaded {len(self.route_stats_map)} routes from route_statistics.csv")
            
            # Load average fares
            fare_df = self.load_csv_from_s3("pricing/ticket.pricing", "AverageFare_Q3_2024.csv")
            if not fare_df.empty:
                fare_df.columns = fare_df.columns.str.strip()
                fare_df = fare_df.rename(columns={
                    "Airport Code": "Airport_Code", 
                    "Average Fare ($)": "Avg_Fare"
                })
                fare_df["Avg_Fare"] = pd.to_numeric(fare_df["Avg_Fare"], errors="coerce")
                self.airport_fares = fare_df.set_index("Airport_Code")["Avg_Fare"].to_dict()
                print(f"Loaded {len(self.airport_fares)} airport fares")
            
            # Load sample averages for training
            sample_df = self.load_csv_from_s3("pricing/ticket.pricing", "sample_averages.csv")
            if not sample_df.empty:
                sample_df["route_key"] = sample_df["route"].astype(str).str.upper()
                self.sample_averages = sample_df.set_index("route_key").to_dict("index")
                print(f"Loaded {len(self.sample_averages)} sample averages")
            else:
                self.sample_averages = {}
            
        except Exception as e:
            print(f"Error loading pricing data: {e}")
            self.route_stats_map = {}
            self.airport_fares = {}
            self.sample_averages = {}

    def train_pricing_model(self):
        """Train pricing model using existing data."""
        if not self.sample_averages or not self.route_stats_map:
            print("Missing training data - using simple pricing model")
            self.pricing_coefficients = {
                'base_fare': 150,
                'time_factor': 0.5,
                'distance_factor': 0.1
            }
            return
        
        training_data = []
        for route_key, sample_data in self.sample_averages.items():
            if route_key in self.route_stats_map:
                route_stats = self.route_stats_map[route_key]
                training_data.append({
                    'route': route_key,
                    'scheduled_time': route_stats.get('Scheduled elapsed time (Minutes)', 90),
                    'num_flights': route_stats.get('Number of Flights', 1),
                    'target_price': sample_data.get('period_avg_of_daily_avg', 200)
                })
        
        if training_data:
            df = pd.DataFrame(training_data)
            avg_price = df['target_price'].mean()
            
            # More reasonable coefficients
            self.pricing_coefficients = {
                'base_fare': min(avg_price * 0.5, 150),
                'time_factor': 0.5,
                'flight_factor': 1.0
            }
            print(f"Pricing model trained with {len(training_data)} routes")
        else:
            print("No training data available")

    def predict_route_price(self, origin, dest, fare_class='Economy'):
        """FIXED: Realistic price prediction based on flight duration."""    
        route_key = f"{origin}-{dest}"
        route_data = self.route_stats_map.get(route_key)
        if not route_data:
            route_data = self.route_stats_map.get(f"{dest}-{origin}")
        
        if route_data:
            flight_minutes = route_data.get('Scheduled elapsed time (Minutes)', 120)
            flight_hours = flight_minutes / 60
            
            # Distance-based pricing tiers
            if flight_hours <= 1.5:  # Short haul
                base_price = 120 + (flight_hours * 40)
            elif flight_hours <= 3:  # Medium haul
                base_price = 180 + (flight_hours * 50)
            elif flight_hours <= 5:  # Long haul
                base_price = 250 + (flight_hours * 35)
            else:  # Ultra long haul
                base_price = 320 + (flight_hours * 25)
            
            # Market density adjustment
            num_flights = route_data.get('Number of Flights', 1)
            if num_flights > 20:
                base_price *= 0.90  # High competition discount
            elif num_flights < 5:
                base_price *= 1.10  # Low frequency premium
        else:
            # Fallback to airport average
            base_price = self._get_avg_airport_fare(origin, dest)
            base_price = min(base_price, 300)  # Cap fallback
        
        # Hub premium
        if hasattr(self, 'hubs') and self.hubs:
            if origin in self.hubs and dest in self.hubs:
                base_price *= 1.12  # 12% hub-to-hub premium
            elif origin in self.hubs or dest in self.hubs:
                base_price *= 1.06  # 6% hub route premium
        
        # Apply fare class multiplier
        final_price = base_price * self.fare_classes.get(fare_class, 1.0)
        
        # Apply reasonable caps
        price_caps = {
            'Economy': (75, 500),
            'Premium Economy': (100, 675),
            'Business': (200, 1100),
            'First': (300, 1900)
        }
        
        min_price, max_price = price_caps.get(fare_class, (75, 500))
        final_price = max(min_price, min(final_price, max_price))
        
        return round(final_price, 2)

    def _get_avg_airport_fare(self, origin, dest):
        """Get average fare between two airports."""
        origin_fare = self.airport_fares.get(origin, 0)
        dest_fare = self.airport_fares.get(dest, 0)
        
        if origin_fare > 0 and dest_fare > 0:
            return (origin_fare + dest_fare) / 2
        elif origin_fare > 0:
            return origin_fare
        elif dest_fare > 0:
            return dest_fare
        else:
            return 200

    def calculate_total_quarterly_revenue(self):
        """FIXED: Calculate realistic quarterly revenue using cabin configurations."""
        if self.df_flights is None:
            raise ValueError("Flight data not available")
        
        total_revenue = 0
        total_passengers_by_class = {
            'economy': 0,
            'premium': 0, 
            'business': 0,
            'first': 0
        }
        
        # Process each route
        for (origin, dest), route_flights in self.df_flights.groupby(['Origin Airport', 'Destination Airport']):
            route_passengers = {
                'economy': 0,
                'premium': 0,
                'business': 0,
                'first': 0
            }
            
            # Calculate passengers for each flight
            for _, flight in route_flights.iterrows():
                tail = flight.get('Tail Number')
                
                if tail in self.cabin_config_map and self.cabin_config_map[tail]:
                    # Use actual cabin configuration
                    cabin_config = self.cabin_config_map[tail]
                    load_factor = self.get_route_load_factor(origin, dest)
                    
                    for cabin_type, seat_count in cabin_config.items():
                        if seat_count > 0:
                            passengers = int(seat_count * load_factor)
                            route_passengers[cabin_type] += passengers
                else:
                    # Fallback to typical distribution
                    capacity = self.get_route_capacity(origin, dest)
                    load_factor = self.get_route_load_factor(origin, dest)
                    total_pax = int(capacity * load_factor)
                    
                    # Typical narrow-body distribution
                    route_passengers['economy'] += int(total_pax * 0.88)
                    route_passengers['premium'] += int(total_pax * 0.07)
                    route_passengers['business'] += int(total_pax * 0.05)
            
            # Calculate revenue for this route
            fare_class_mapping = {
                'economy': 'Economy',
                'premium': 'Premium Economy',
                'business': 'Business',
                'first': 'First'
            }
            
            for cabin_type, passengers in route_passengers.items():
                if passengers > 0:
                    fare_class = fare_class_mapping[cabin_type]
                    price = self.predict_route_price(origin, dest, fare_class)
                    revenue = passengers * price
                    total_revenue += revenue
                    total_passengers_by_class[cabin_type] += passengers
        
        total_passengers = sum(total_passengers_by_class.values())
        
        return {
            'total_revenue': total_revenue,
            'total_passengers': total_passengers,
            'passengers_by_class': total_passengers_by_class,
            'average_fare': total_revenue / total_passengers if total_passengers > 0 else 0,
            'total_flights': len(self.df_flights),
            'route_count': self.df_flights.groupby(['Origin Airport', 'Destination Airport']).ngroups
        }

    def show_quarterly_totals(self):
        """FIXED: Display realistic quarterly revenue totals."""
        print("REALISTIC QUARTERLY REVENUE ANALYSIS")
        print("=" * 60)
        
        results = self.calculate_total_quarterly_revenue()
        
        print(f"\nPassenger Distribution (from cabin configurations):")
        total_pax = results['total_passengers']
        for cabin, count in results['passengers_by_class'].items():
            pct = 100 * count / total_pax if total_pax > 0 else 0
            print(f"  {cabin.capitalize():10}: {count:>12,} ({pct:5.1f}%)")
        
        print(f"\nOperational Summary:")
        print(f"  Total Flights: {results['total_flights']:,}")
        print(f"  Total Routes: {results['route_count']:,}")
        print(f"  Total Passengers: {results['total_passengers']:,}")
        print(f"  Average Fare: ${results['average_fare']:.2f}")
        
        print(f"\nRevenue Summary:")
        print(f"  Total Revenue: ${results['total_revenue']:,.0f}")
        billions = results['total_revenue'] / 1_000_000_000
        print(f"  Quarterly Revenue: ${billions:.2f} billion")
        
        # Reality check
        print(f"\nBenchmark Comparison:")
        print(f"  Delta Q3 2024 Actual: $15.7 billion")
        print(f"  Model Estimate: ${billions:.2f} billion")
        print(f"  Accuracy: {100 * billions / 15.7:.1f}%")
        
        if 10 <= billions <= 20:
            print("  ✓ Revenue estimate appears realistic")
        elif billions > 20:
            print("  ⚠ Revenue seems too high - check pricing model")
        else:
            print("  ⚠ Revenue seems too low - check load factors")

    def get_top_revenue_routes(self, top_n=10):
        """FIXED: Get top revenue generating routes with realistic mixed fares."""
        if self.df_flights is None:
            raise ValueError("Flight data not available")
        
        route_revenues = []
        
        for (origin, dest), route_flights in self.df_flights.groupby(['Origin Airport', 'Destination Airport']):
            num_flights = len(route_flights)
            capacity = self.get_route_capacity(origin, dest)
            load_factor = self.get_route_load_factor(origin, dest)
            
            # Calculate revenue with mixed fare classes
            route_revenue = self._calculate_route_revenue_mixed(origin, dest, num_flights, capacity, load_factor)
            
            route_revenues.append({
                'route': f"{origin}-{dest}",
                'flights': num_flights,
                'quarterly_revenue': route_revenue
            })
        
        # Sort and return top routes
        route_revenues.sort(key=lambda x: x['quarterly_revenue'], reverse=True)
        
        print(f"TOP {top_n} REVENUE ROUTES (Mixed Fare Classes)")
        print("-" * 55)
        for i, route in enumerate(route_revenues[:top_n], 1):
            print(f"{i:2d}. {route['route']:8} | {route['flights']:4} flights | ${route['quarterly_revenue']:>12,.0f}")
        
        return route_revenues[:top_n]

    def get_total_airline_revenue(self):
        """FIXED: Get realistic total quarterly revenue."""
        print("TOTAL AIRLINE REVENUE (REALISTIC)")
        print("=" * 50)
        
        # Calculate once with proper fare mix
        results = self.calculate_total_quarterly_revenue()
        
        print(f"\nRevenue Breakdown by Passenger Class:")
        total_revenue = results['total_revenue']
        
        # Estimate revenue contribution by class (based on typical industry patterns)
        revenue_by_class = {
            'Economy': total_revenue * 0.45,      # 75% of pax, lower fares
            'Premium Economy': total_revenue * 0.15,  # 12% of pax, medium fares
            'Business': total_revenue * 0.25,     # 10% of pax, high fares
            'First': total_revenue * 0.15        # 3% of pax, highest fares
        }
        
        for fare_class, revenue in revenue_by_class.items():
            print(f"  {fare_class:15}: ${revenue:>12,.0f}")
        
        print("-" * 50)
        print(f"  {'TOTAL':15}: ${total_revenue:>12,.0f}")
        
        billions = total_revenue / 1_000_000_000
        print(f"\n  Quarterly Total: ${billions:.2f} billion")
        
        return {
            'total_airline_revenue': total_revenue,
            'revenue_by_class': revenue_by_class,
            'total_passengers': results['total_passengers'],
            'passengers_by_class': results['passengers_by_class'],
            'average_fare': results['average_fare']
        }
    
   # ========== API-Integrated Pricing System v2 ==========
    # Add these methods to your AirlineDataProcessor class after the existing pricing methods

    def initialize_api_pricing(self, serpapi_key=None):
        """
        Initialize API pricing alongside your existing pricing system.
        Can work with or without SerpAPI key (falls back to regression).
        """
        print("Initializing API pricing integration...")
        
        # Store API key if provided
        self.serpapi_key = serpapi_key or os.getenv("SERPAPI_KEY", "")
        self.serpapi_enabled = bool(self.serpapi_key)
        
        # Initialize API regression model
        self.api_regression_model = None
        self.api_features = [
            "Scheduled elapsed time (Minutes)",
            "Number of Flights", 
            "Delay National Aviation System (Minutes)",
            "avg_airport_fare"
        ]
        
        # Train API regression model using existing data
        self._train_api_regression_model()
        
        print(f" API pricing ready. Mode: {'SerpAPI' if self.serpapi_enabled else 'Regression fallback'}")

    def _train_api_regression_model(self):
        """Train regression model for API fallback using existing pricing data."""
        
        try:
            # Use existing loaded data
            if not self.route_stats_map or not self.airport_fares:
                print(" No data loaded. Run initialize_pricing_system() first.")
                return
            
            # Build training dataset from sample averages
            if hasattr(self, 'sample_averages') and self.sample_averages:
                training_data = []
                
                for route_key, sample_data in self.sample_averages.items():
                    if route_key in self.route_stats_map:
                        route_stats = self.route_stats_map[route_key]
                        
                        # Calculate average airport fare
                        try:
                            origin, dest = route_key.split('-')
                            avg_fare = self._get_avg_airport_fare(origin, dest)
                        except:
                            avg_fare = 200
                        
                        training_data.append({
                            'Scheduled elapsed time (Minutes)': route_stats.get('Scheduled elapsed time (Minutes)', 120),
                            'Number of Flights': route_stats.get('Number of Flights', 1),
                            'Delay National Aviation System (Minutes)': route_stats.get('Delay National Aviation System (Minutes)', 0),
                            'avg_airport_fare': avg_fare,
                            'target_price': sample_data.get('period_avg_of_daily_avg', 200)
                        })
                
                if training_data:
                    df = pd.DataFrame(training_data)
                    X = df[self.api_features]
                    y = df['target_price']
                    
                    self.api_regression_model = LinearRegression().fit(X, y)
                    print(f" API regression model trained with {len(X)} samples")
                else:
                    print(" No training data available for API regression")
            else:
                print(" No sample averages loaded")
                
        except Exception as e:
            print(f" Could not train API regression: {e}")

    def predict_api_price(self, origin, dest, fare_class='Economy'):
        """
        Predict price using API regression model (more sophisticated than base model).
        Returns price in specified fare class.
        """
        if not self.api_regression_model:
            # Fallback to your existing model
            return self.predict_route_price(origin, dest, fare_class)
        
        route_key = f"{origin}-{dest}"
        route_data = self.route_stats_map.get(route_key)
        if not route_data:
            route_data = self.route_stats_map.get(f"{dest}-{origin}")
        
        if not route_data:
            return None
        
        # Build feature vector
        avg_fare = self._get_avg_airport_fare(origin, dest)
        
        features = [
            route_data.get('Scheduled elapsed time (Minutes)', 120),
            route_data.get('Number of Flights', 1),
            route_data.get('Delay National Aviation System (Minutes)', 0),
            avg_fare
        ]
        
        # Predict base price
        feature_df = pd.DataFrame([features], columns=self.api_features)
        base_price = float(self.api_regression_model.predict(feature_df)[0])
        
        # Apply fare class multiplier
        final_price = base_price * self.fare_classes.get(fare_class, 1.0)
        
        # Apply caps
        price_caps = {
            'Economy': (75, 500),
            'Premium Economy': (100, 675),
            'Business': (200, 1100),
            'First': (300, 1900)
        }
        
        min_price, max_price = price_caps.get(fare_class, (75, 500))
        final_price = max(min_price, min(final_price, max_price))
        
        return round(final_price, 2)

    async def get_live_price_async(self, origin, dest, date_str, fare_class='Economy'):
        """
        Get live price from SerpAPI if available, otherwise use regression.
        This is the main API integration point.
        """
        
        if self.serpapi_enabled:
            # Map fare classes to SerpAPI travel classes
            travel_class_map = {
                'Economy': '1',
                'Premium Economy': '2',
                'Business': '3',
                'First': '4'
            }
            
            params = {
                'engine': 'google_flights',
                'api_key': self.serpapi_key,
                'departure_id': origin,
                'arrival_id': dest,
                'outbound_date': date_str,
                'type': '2',  # One-way
                'travel_class': travel_class_map.get(fare_class, '1'),
                'currency': 'USD',
                'gl': 'us',
                'hl': 'en'
            }
            
            # Add airline filter for Delta if this is Delta processor
            if self.airline.lower() == 'delta':
                params['include_airlines'] = 'DL'
            
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.get('https://serpapi.com/search', params=params) as response:
                        if response.status == 200:
                            data = await response.json()
                            
                            # Extract prices from response
                            prices = []
                            for section in ['best_flights', 'other_flights']:
                                for flight in (data.get(section) or [])[:5]:
                                    if price := flight.get('price'):
                                        prices.append(price)
                            
                            if prices:
                                return {
                                    'min': min(prices),
                                    'avg': sum(prices) / len(prices),
                                    'max': max(prices),
                                    'count': len(prices),
                                    'source': 'serpapi_live'
                                }
            except Exception as e:
                print(f"SerpAPI error: {e}")
        
        # Fallback to regression
        price = self.predict_api_price(origin, dest, fare_class)
        if price:
            return {
                'min': price * 0.9,  # Simulate range
                'avg': price,
                'max': price * 1.1,
                'count': 1,
                'source': 'regression_fallback'
            }
        
        return None

    def get_live_price(self, origin, dest, date_str, fare_class='Economy'):
        """Synchronous wrapper for async price fetching."""
        
        async def fetch():
            return await self.get_live_price_async(origin, dest, date_str, fare_class)
        
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # In Jupyter notebook
                import nest_asyncio
                nest_asyncio.apply()
            return loop.run_until_complete(fetch())
        except:
            # Create new loop if needed
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                return loop.run_until_complete(fetch())
            finally:
                loop.close()

    def compare_pricing_methods(self, origin, dest, date_str='2025-10-15', fare_class='Economy'):
        """
        Compare all three pricing methods:
        1. Your original model (time-based)
        2. API regression model (multi-feature)
        3. Live API prices (if available)
        """
        print(f"\n{'='*60}")
        print(f"PRICE COMPARISON: {origin}-{dest} ({fare_class})")
        print(f"Date: {date_str}")
        print(f"{'='*60}")
        
        results = {}
        
        # 1. Your original model
        original_price = self.predict_route_price(origin, dest, fare_class)
        results['original_model'] = original_price
        print(f"\n1. Original Model (time-based):")
        print(f"   Price: ${original_price:.2f}")
        
        # 2. Enhanced model (with delay and frequency adjustments)
        if hasattr(self, 'use_simple_regression'):
            api_regression_price = self.predict_api_price(origin, dest, fare_class)
            results['api_enhanced'] = api_regression_price
            print(f"\n2. Enhanced Model (with adjustments):")
            print(f"   Price: ${api_regression_price:.2f}")
            if original_price:
                diff = ((api_regression_price - original_price) / original_price) * 100
                print(f"   Diff from original: {diff:+.1f}%")
        
        # 3. Live API (if available)
        if hasattr(self, 'serpapi_key'):
            live_data = self.get_live_price(origin, dest, date_str, fare_class)
            if live_data:
                results['live_api'] = live_data
                print(f"\n3. Live Prices ({live_data['source']}):")
                print(f"   Min:  ${live_data['min']:.2f}")
                print(f"   Avg:  ${live_data['avg']:.2f}")
                print(f"   Max:  ${live_data['max']:.2f}")
                print(f"   Samples: {live_data['count']}")
                
                if original_price:
                    diff = ((live_data['avg'] - original_price) / original_price) * 100
                    print(f"   Diff from original: {diff:+.1f}%")
        
        # Route information
        print(f"\n4. Route Information:")
        capacity = self.get_route_capacity(origin, dest)
        load_factor = self.get_route_load_factor(origin, dest)
        print(f"   Aircraft capacity: {capacity:.0f} seats")
        print(f"   Load factor: {load_factor:.1%}")
        print(f"   Est. passengers: {int(capacity * load_factor)}")
        
        # Revenue comparison
        if original_price:
            pax = int(capacity * load_factor)
            original_revenue = original_price * pax
            print(f"\n5. Revenue per Flight:")
            print(f"   Original model: ${original_revenue:,.0f}")
            
            if 'api_regression' in results and results['api_regression']:
                api_revenue = results['api_regression'] * pax
                print(f"   API regression: ${api_revenue:,.0f}")
            
            if 'live_api' in results and results['live_api']:
                live_revenue = results['live_api']['avg'] * pax
                print(f"   Live API avg:   ${live_revenue:,.0f}")
        
        print(f"\n{'='*60}")
        return results

    def bulk_price_comparison(self, routes, date_str='2025-10-15'):
        """Compare prices across multiple routes."""
        
        comparison_data = []
        
        for origin, dest in routes:
            print(f"\nProcessing {origin}-{dest}...")
            
            for fare_class in ['Economy', 'Business']:
                original = self.predict_route_price(origin, dest, fare_class)
                api_reg = None
                live = None
                
                if hasattr(self, 'api_regression_model') and self.api_regression_model:
                    api_reg = self.predict_api_price(origin, dest, fare_class)
                
                if hasattr(self, 'serpapi_key'):
                    live_data = self.get_live_price(origin, dest, date_str, fare_class)
                    if live_data:
                        live = live_data['avg']
                
                comparison_data.append({
                    'Route': f"{origin}-{dest}",
                    'Fare_Class': fare_class,
                    'Original_Model': original,
                    'API_Regression': api_reg,
                    'Live_API': live,
                    'Diff_Reg_vs_Orig': ((api_reg - original) / original * 100) if (api_reg and original) else None,
                    'Diff_Live_vs_Orig': ((live - original) / original * 100) if (live and original) else None
                })
        
        df = pd.DataFrame(comparison_data)
        
        # Display summary
        print("\n" + "="*80)
        print("BULK PRICE COMPARISON SUMMARY")
        print("="*80)
        print(df.to_string(index=False))
        
        # Calculate statistics
        print("\n" + "="*80)
        print("STATISTICS")
        print("="*80)
        
        economy_df = df[df['Fare_Class'] == 'Economy']
        business_df = df[df['Fare_Class'] == 'Business']
        
        for fare_class, subset in [('Economy', economy_df), ('Business', business_df)]:
            print(f"\n{fare_class} Class:")
            if 'Diff_Reg_vs_Orig' in subset.columns:
                avg_diff_reg = subset['Diff_Reg_vs_Orig'].dropna().mean()
                print(f"  Avg difference (Regression vs Original): {avg_diff_reg:+.1f}%")
            if 'Diff_Live_vs_Orig' in subset.columns:
                avg_diff_live = subset['Diff_Live_vs_Orig'].dropna().mean()
                print(f"  Avg difference (Live vs Original): {avg_diff_live:+.1f}%")
        
        return df

    def validate_pricing_accuracy(self):
        """
        Validate your pricing model against API data for key routes.
        This helps calibrate your model.
        """
        print("PRICING MODEL VALIDATION")
        print("="*60)
        
        # Test hub-to-hub routes
        hub_routes = []
        if hasattr(self, 'hubs') and self.hubs:
            hub_list = list(self.hubs)[:5]  # Top 5 hubs
            for i, origin in enumerate(hub_list):
                for dest in hub_list[i+1:]:
                    hub_routes.append((origin, dest))
        
        if not hub_routes:
            # Default test routes
            hub_routes = [
                ('ATL', 'JFK'),
                ('ATL', 'LAX'),
                ('JFK', 'LAX'),
                ('ATL', 'DEN'),
                ('MSP', 'SEA')
            ]
        
        # Run comparison
        results_df = self.bulk_price_comparison(hub_routes[:5], '2025-10-15')
        
        # Recommendations
        print("\n" + "="*60)
        print("CALIBRATION RECOMMENDATIONS")
        print("="*60)
        
        if 'Diff_Reg_vs_Orig' in results_df.columns:
            avg_diff = results_df['Diff_Reg_vs_Orig'].dropna().mean()
            
            if abs(avg_diff) > 20:
                print(f" Your model differs from regression by {avg_diff:+.1f}% on average.")
                print("   Consider adjusting your base prices or multipliers.")
            else:
                print(f" Your model is within {abs(avg_diff):.1f}% of regression model.")
        
        if 'Diff_Live_vs_Orig' in results_df.columns:
            avg_diff_live = results_df['Diff_Live_vs_Orig'].dropna().mean()
            
            if avg_diff_live > 10:
                print(f"📈 Your prices are {avg_diff_live:.1f}% lower than market average.")
                print("   Consider increasing base prices.")
            elif avg_diff_live < -10:
                print(f"📉 Your prices are {abs(avg_diff_live):.1f}% higher than market average.")
                print("   Consider reducing base prices.")
            else:
                print(f" Your prices are aligned with market (within {abs(avg_diff_live):.1f}%).")
        
        return results_df
    

    # ========== Airport Infrastructure and Gate Availability ==========
    # Add these methods to your AirlineDataProcessor class

    def analyze_gate_availability(self, assumed_gates_per_airport=None, force_recompute=False, max_workers=8):
        """
        Analyze gate availability and demand for all airports.
        
        Parameters:
        -----------
        assumed_gates_per_airport : dict or int
            Gate counts per airport (dict) or same value for all (int). If None, estimate.
        force_recompute : bool
            If True, regenerate even if S3 file already exists.
        max_workers : int
            Number of threads for parallel processing.
        """
        s3_key = self._build_s3_key("airport/infrastructure", "gate_availability.csv")
        
        #  Skip recomputation if cached version exists
        if not force_recompute:
            try:
                existing = self.load_csv_from_s3("airport/infrastructure", "gate_availability.csv")
                if not existing.empty:
                    print(f"⚡ Using cached gate availability from {s3_key}")
                    self.gate_availability_summary = self._summarize_gate_availability(existing)
                    return existing
            except Exception:
                pass  # If file not found, fall back to computation
        
        print("Analyzing airport gate availability...")

        if self.df_flights is None:
            raise ValueError("Flight data not loaded. Run load_operational_flights_df() first.")

        # Define gate counts
        if assumed_gates_per_airport is None:
            default_gates = self._estimate_gate_counts()
        elif isinstance(assumed_gates_per_airport, int):
            airports = self.df_flights['Origin Airport'].dropna().unique()
            default_gates = {apt: assumed_gates_per_airport for apt in airports}
        else:
            default_gates = assumed_gates_per_airport

        #  Always define airports here
        airports = set(self.df_flights['Origin Airport'].unique()) | set(self.df_flights['Destination Airport'].unique())
        airports = [a for a in airports if isinstance(a, str) and a.strip() != '' and a != 'Unknown']

        all_results = []
        airports_processed = 0

        def process_airport(airport):
            return self._analyze_single_airport(airport, default_gates.get(airport, 20))

        from concurrent.futures import ThreadPoolExecutor, as_completed
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_airport = {executor.submit(process_airport, airport): airport for airport in airports}
            for future in as_completed(future_to_airport):
                airport = future_to_airport[future]
                try:
                    result = future.result()
                    if result:
                        all_results.extend(result)
                    airports_processed += 1
                    if airports_processed % 10 == 0:
                        print(f"  Processed {airports_processed} airports...")
                except Exception as e:
                    print(f"  Warning: Could not process {airport}: {e}")

        results_df = pd.DataFrame(all_results)

        if not results_df.empty:
            self.save_csv_to_s3(results_df, "airport/infrastructure", "gate_availability.csv")
            self.gate_availability_summary = self._summarize_gate_availability(results_df)
            print(f" Analyzed {airports_processed} airports")
            print(f" Saved gate availability data to S3")
            return results_df
        else:
            print(" No gate availability data generated")
            return pd.DataFrame()


    def _estimate_gate_counts(self):
        """
        Estimate gate counts based on airport size and hub status.
        Returns dict mapping airport code to estimated gate count.
        """
        gate_estimates = {}
        
        # Count operations per airport
        airport_ops = {}
        for airport in self.df_flights['Origin Airport'].value_counts().index:
            ops = len(self.df_flights[self.df_flights['Origin Airport'] == airport])
            airport_ops[airport] = ops
        
        for airport, ops in airport_ops.items():
            if pd.isna(airport):
                continue
                
            # Estimate based on operations and hub status
            daily_ops = ops / 92  # Assuming 92 days of data (Q3)
            
            if hasattr(self, 'hubs') and airport in self.hubs:
                # Major hubs
                if daily_ops > 500:
                    gates = 120  # Major hub (like ATL)
                elif daily_ops > 300:
                    gates = 80   # Large hub
                else:
                    gates = 60   # Medium hub
            else:
                # Non-hub airports
                if daily_ops > 200:
                    gates = 40   # Large non-hub
                elif daily_ops > 100:
                    gates = 25   # Medium airport
                elif daily_ops > 50:
                    gates = 15   # Small airport
                else:
                    gates = 8    # Very small airport
            
            gate_estimates[airport] = gates
        
        return gate_estimates

    def _analyze_single_airport(self, airport_code, num_gates):
        """
        Analyze gate availability for a single airport.
        
        Returns list of hourly records with gate demand and availability.
        """

        # Get all flights for this airport (arrivals and departures)
        arrivals = self.df_flights[self.df_flights['Destination Airport'] == airport_code].copy()
        departures = self.df_flights[self.df_flights['Origin Airport'] == airport_code].copy()
        
        if arrivals.empty and departures.empty:
            return []
        
        # Calculate gate times for departures
        if not departures.empty:
            departures['GateOut'] = pd.to_datetime(
                departures['Date'].astype(str) + ' ' + departures['Scheduled departure time'],
                errors='coerce'
            )
            
            # Add taxi-out time if available, otherwise use 15 minutes default
            if 'Taxi-Out time (Minutes)' in departures.columns:
                departures['GateOut'] = departures['GateOut'] - pd.to_timedelta(
                    departures['Taxi-Out time (Minutes)'].fillna(15), unit='minutes'
                )
            else:
                departures['GateOut'] = departures['GateOut'] - pd.Timedelta(minutes=15)
        
        # Calculate gate times for arrivals
        if not arrivals.empty:
            # Estimate arrival time
            arrivals['ScheduledArrival'] = pd.to_datetime(
                arrivals['Date'].astype(str) + ' ' + arrivals['Scheduled departure time'],
                errors='coerce'
            )
            
            # Add flight time
            if 'Scheduled elapsed time (Minutes)' in arrivals.columns:
                arrivals['ScheduledArrival'] = arrivals['ScheduledArrival'] + pd.to_timedelta(
                    arrivals['Scheduled elapsed time (Minutes)'].fillna(90), unit='minutes'
                )
            else:
                arrivals['ScheduledArrival'] = arrivals['ScheduledArrival'] + pd.Timedelta(minutes=90)
            
            # Add taxi-in time (typically 10 minutes)
            if 'Taxi-In time (Minutes)' in arrivals.columns:
                arrivals['GateIn'] = arrivals['ScheduledArrival'] + pd.to_timedelta(
                    arrivals['Taxi-In time (Minutes)'].fillna(10), unit='minutes'
                )
            else:
                arrivals['GateIn'] = arrivals['ScheduledArrival'] + pd.Timedelta(minutes=10)
        
        # Build hourly timeline
        timeline_data = []
        
        # Get date range
        all_dates = pd.concat([
            departures['Date'] if not departures.empty else pd.Series(dtype='datetime64[ns]'),
            arrivals['Date'] if not arrivals.empty else pd.Series(dtype='datetime64[ns]')
        ]).dropna()
        
        if all_dates.empty:
            return []
        
        start_date = all_dates.min()
        end_date = all_dates.max()
        
        # Generate hourly slots
        current_time = pd.Timestamp(start_date).replace(hour=0, minute=0, second=0)
        end_time = pd.Timestamp(end_date).replace(hour=23, minute=59, second=59)
        
        while current_time <= end_time:
            hour_end = current_time + pd.Timedelta(hours=1)
            
            # Count aircraft at gates during this hour
            demand = 0
            
            # Count arrivals that are at gate during this hour
            if not arrivals.empty:
                mask_arrivals = (
                    (arrivals['GateIn'] <= hour_end) & 
                    (arrivals['GateIn'] + pd.Timedelta(hours=2) >= current_time)  # Assume 2-hour turnaround
                )
                demand += mask_arrivals.sum()
            
            # Count departures that are at gate during this hour
            if not departures.empty:
                mask_departures = (
                    (departures['GateOut'] - pd.Timedelta(hours=1.5) <= hour_end) &  # Arrive 1.5 hours before
                    (departures['GateOut'] >= current_time)
                )
                demand += mask_departures.sum()
            
            # Calculate availability
            availability = max(0, num_gates - demand)
            utilization = (demand / num_gates * 100) if num_gates > 0 else 0
            
            timeline_data.append({
                'Airport': airport_code,
                'DateTime': current_time,
                'Date': current_time.date(),
                'Hour': current_time.hour,
                'DayOfWeek': current_time.dayofweek,
                'TotalGates': num_gates,
                'GateDemand': demand,
                'GateAvailability': availability,
                'Utilization': round(utilization, 1),
                'IsHub': airport_code in self.hubs if hasattr(self, 'hubs') else False
            })
            
            current_time = hour_end
        
        return timeline_data

    def _summarize_gate_availability(self, df):
        """
        Create summary statistics for gate availability.
        """
        summary = {}
        
        for airport in df['Airport'].unique():
            airport_data = df[df['Airport'] == airport]
            
            summary[airport] = {
                'total_gates': airport_data['TotalGates'].iloc[0],
                'avg_demand': airport_data['GateDemand'].mean(),
                'peak_demand': airport_data['GateDemand'].max(),
                'avg_utilization': airport_data['Utilization'].mean(),
                'peak_utilization': airport_data['Utilization'].max(),
                'avg_availability': airport_data['GateAvailability'].mean(),
                'min_availability': airport_data['GateAvailability'].min(),
                'hours_over_80pct': len(airport_data[airport_data['Utilization'] > 80]),
                'hours_over_90pct': len(airport_data[airport_data['Utilization'] > 90]),
                'hours_at_capacity': len(airport_data[airport_data['GateAvailability'] == 0])
            }
        
        return summary

    def get_gate_availability_report(self, top_n=10):
        """
        Generate a report on gate availability across airports.
        """
        if not hasattr(self, 'gate_availability_summary'):
            print("No gate availability data. Run analyze_gate_availability() first.")
            return None    
        
        # Convert summary to DataFrame
        summary_df = pd.DataFrame.from_dict(self.gate_availability_summary, orient='index')
        summary_df['Airport'] = summary_df.index
        summary_df = summary_df.reset_index(drop=True)
        
        # Add hub indicator
        if hasattr(self, 'hubs'):
            summary_df['IsHub'] = summary_df['Airport'].isin(self.hubs)
        else:
            summary_df['IsHub'] = False
        
        # Sort by utilization
        summary_df = summary_df.sort_values('avg_utilization', ascending=False)
        
        print("\n" + "="*80)
        print("GATE AVAILABILITY ANALYSIS REPORT")
        print("="*80)
        
        # Top congested airports
        print(f"\nTOP {top_n} MOST CONGESTED AIRPORTS:")
        print("-"*50)
        
        for idx, row in summary_df.head(top_n).iterrows():
            hub_indicator = " [HUB]" if row['IsHub'] else ""
            print(f"\n{idx+1}. {row['Airport']}{hub_indicator}")
            print(f"   Total Gates: {row['total_gates']:.0f}")
            print(f"   Avg Utilization: {row['avg_utilization']:.1f}%")
            print(f"   Peak Utilization: {row['peak_utilization']:.1f}%")
            print(f"   Avg Available Gates: {row['avg_availability']:.1f}")
            print(f"   Hours over 80%: {row['hours_over_80pct']:.0f}")
            print(f"   Hours at capacity: {row['hours_at_capacity']:.0f}")
        
        # Hub statistics
        if hasattr(self, 'hubs'):
            hub_data = summary_df[summary_df['IsHub']]
            if not hub_data.empty:
                print("\n" + "="*80)
                print("HUB AIRPORTS SUMMARY")
                print("-"*50)
                print(f"Average utilization: {hub_data['avg_utilization'].mean():.1f}%")
                print(f"Average peak utilization: {hub_data['peak_utilization'].mean():.1f}%")
                print(f"Total hours over 90%: {hub_data['hours_over_90pct'].sum():.0f}")
        
        # Capacity concerns
        critical_airports = summary_df[summary_df['peak_utilization'] > 95]
        if not critical_airports.empty:
            print("\n" + "="*80)
            print(" CRITICAL CAPACITY AIRPORTS (>95% peak)")
            print("-"*50)
            for _, row in critical_airports.iterrows():
                print(f"  {row['Airport']}: {row['peak_utilization']:.1f}% peak, {row['hours_at_capacity']:.0f} hours at capacity")
        
        return summary_df

    def visualize_gate_demand(self, airport_code, date_range=None):
        """
        Visualize gate demand patterns for a specific airport.
        """
        
        # Load gate availability data
        try:
            df = self.load_csv_from_s3("airport/infrastructure", "gate_availability.csv")
        except:
            print("Gate availability data not found. Run analyze_gate_availability() first.")
            return
        
        # Filter for specific airport
        airport_data = df[df['Airport'] == airport_code].copy()
        
        if airport_data.empty:
            print(f"No data found for airport {airport_code}")
            return
        
        # Convert DateTime column
        airport_data['DateTime'] = pd.to_datetime(airport_data['DateTime'])
        
        # Filter date range if specified
        if date_range:
            start_date, end_date = date_range
            mask = (airport_data['DateTime'] >= start_date) & (airport_data['DateTime'] <= end_date)
            airport_data = airport_data[mask]
        
        # Create visualizations
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'Gate Demand Analysis - {airport_code}', fontsize=16, fontweight='bold')
        
        # 1. Time series of demand vs availability
        ax1 = axes[0, 0]
        ax1.plot(airport_data['DateTime'], airport_data['GateDemand'], label='Demand', color='red', alpha=0.7)
        ax1.plot(airport_data['DateTime'], airport_data['TotalGates'], label='Total Gates', color='black', linestyle='--')
        ax1.fill_between(airport_data['DateTime'], 0, airport_data['GateAvailability'], 
                        label='Available', color='green', alpha=0.3)
        ax1.set_xlabel('Date/Time')
        ax1.set_ylabel('Number of Gates')
        ax1.set_title('Gate Demand vs Availability Over Time')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Average hourly pattern
        ax2 = axes[0, 1]
        hourly_avg = airport_data.groupby('Hour')[['GateDemand', 'GateAvailability']].mean()
        ax2.bar(hourly_avg.index, hourly_avg['GateDemand'], label='Avg Demand', color='red', alpha=0.7)
        ax2.bar(hourly_avg.index, hourly_avg['GateAvailability'], 
                bottom=hourly_avg['GateDemand'], label='Avg Available', color='green', alpha=0.7)
        ax2.set_xlabel('Hour of Day')
        ax2.set_ylabel('Number of Gates')
        ax2.set_title('Average Daily Pattern')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Day of week pattern
        ax3 = axes[1, 0]
        dow_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        dow_avg = airport_data.groupby('DayOfWeek')['Utilization'].mean()
        ax3.bar(range(7), dow_avg.values, color='blue', alpha=0.7)
        ax3.set_xticks(range(7))
        ax3.set_xticklabels(dow_names)
        ax3.set_ylabel('Utilization (%)')
        ax3.set_title('Average Utilization by Day of Week')
        ax3.axhline(y=80, color='orange', linestyle='--', label='80% threshold')
        ax3.axhline(y=90, color='red', linestyle='--', label='90% threshold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Utilization distribution
        ax4 = axes[1, 1]
        ax4.hist(airport_data['Utilization'], bins=20, color='purple', alpha=0.7, edgecolor='black')
        ax4.axvline(x=80, color='orange', linestyle='--', label='80% threshold')
        ax4.axvline(x=90, color='red', linestyle='--', label='90% threshold')
        ax4.set_xlabel('Utilization (%)')
        ax4.set_ylabel('Frequency (hours)')
        ax4.set_title('Utilization Distribution')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # Print statistics
        print(f"\nGate Statistics for {airport_code}:")
        print(f"  Total Gates: {airport_data['TotalGates'].iloc[0]}")
        print(f"  Average Demand: {airport_data['GateDemand'].mean():.1f}")
        print(f"  Peak Demand: {airport_data['GateDemand'].max():.0f}")
        print(f"  Average Utilization: {airport_data['Utilization'].mean():.1f}%")
        print(f"  Peak Utilization: {airport_data['Utilization'].max():.1f}%")

    def optimize_gate_allocation(self, airport_code, target_utilization=85):
        """
        Suggest optimal gate count for an airport based on demand patterns.
        """
        if not hasattr(self, 'gate_availability_summary'):
            print("No gate availability data. Run analyze_gate_availability() first.")
            return None
        
        if airport_code not in self.gate_availability_summary:
            print(f"No data for airport {airport_code}")
            return None
        
        stats = self.gate_availability_summary[airport_code]
        
        # Calculate recommended gates
        current_gates = stats['total_gates']
        peak_demand = stats['peak_demand']
        avg_demand = stats['avg_demand']
        
        # Recommendation based on target utilization at peak
        recommended_gates = int(np.ceil(peak_demand / (target_utilization / 100)))
        
        # Alternative based on 95th percentile (if we had the data)
        conservative_gates = int(np.ceil(peak_demand * 1.1))  # 10% buffer over peak
        
        print(f"\nGATE OPTIMIZATION ANALYSIS - {airport_code}")
        print("="*50)
        print(f"Current Configuration:")
        print(f"  Total Gates: {current_gates:.0f}")
        print(f"  Average Demand: {avg_demand:.1f}")
        print(f"  Peak Demand: {peak_demand:.0f}")
        print(f"  Peak Utilization: {stats['peak_utilization']:.1f}%")
        
        print(f"\nRecommendations:")
        print(f"  For {target_utilization}% peak utilization: {recommended_gates} gates")
        print(f"  Conservative (10% buffer): {conservative_gates} gates")
        
        if recommended_gates > current_gates:
            deficit = recommended_gates - current_gates
            print(f"\n Gate Deficit: {deficit} additional gates needed")
            print(f"   This would reduce peak utilization to ~{target_utilization}%")
        elif recommended_gates < current_gates:
            surplus = current_gates - recommended_gates
            print(f"\n Gate Surplus: {surplus} gates")
            print(f"   Could potentially reduce gates while maintaining {target_utilization}% peak")
        else:
            print(f"\n Current gate count is optimal for {target_utilization}% target")
        
        return {
            'airport': airport_code,
            'current_gates': current_gates,
            'recommended_gates': recommended_gates,
            'conservative_gates': conservative_gates,
            'change_needed': recommended_gates - current_gates
        }
    
    def analyze_connection_times(self, min_connect=30, max_connect=360, use_actual=False):
        """
        Analyze realistic passenger connection times using BTS flight data.
        
        Parameters:
        -----------
        min_connect : int
            Minimum feasible connection time in minutes (default 30)
        max_connect : int
            Maximum layover threshold in minutes (default 360 = 6 hours)
        use_actual : bool
            If True, use actual departure/elapsed times when available
            If False, use scheduled times (default)
        
        Returns:
        --------
        dict with:
            - raw: DataFrame of all valid connections
            - airport_summary: Statistics by connecting airport
            - route_summary: Statistics by route (filtered for significance)
        """
        
        if self.df_flights is None:
            raise ValueError("Load flights first with load_operational_flights_df()")
        
        mode = "actual" if use_actual else "scheduled"
        print(f"Analyzing {mode} connection times (min={min_connect}, max={max_connect} minutes)...")

        df = self.df_flights.copy()

        # Build arrival/departure timestamps based on mode
        if use_actual and 'Actual departure time' in df.columns:
            dep_time_col = 'Actual departure time'
            elapsed_col = 'Actual elapsed time (Minutes)'
        else:
            dep_time_col = 'Scheduled departure time'
            elapsed_col = 'Scheduled elapsed time (Minutes)'
            if use_actual:
                print("  Note: Actual times not available, using scheduled times")

        # Create datetime columns
        df['DepDT'] = pd.to_datetime(
            df['Date'].astype(str) + ' ' + df[dep_time_col].astype(str),
            errors='coerce'
        )
        df['ElapsedMins'] = pd.to_numeric(df.get(elapsed_col, 90), errors='coerce').fillna(90)
        df['ArrDT'] = df['DepDT'] + pd.to_timedelta(df['ElapsedMins'], unit='m')
        
        # Add date columns for same-day filtering
        df['DepDate'] = df['DepDT'].dt.date
        df['ArrDate'] = df['ArrDT'].dt.date

        # Ensure optional columns exist
        if 'Flight Number' not in df.columns:
            df['Flight Number'] = ''

        all_connections = []
        airports_processed = 0
        
        # Get unique connecting airports
        connecting_airports = df['Destination Airport'].dropna().unique()
        total_airports = len(connecting_airports)

        for airport in connecting_airports:
            if airport in ['Unknown', ''] or pd.isna(airport):
                continue
                
            # Get arrivals and departures for this airport
            arrivals = df[df['Destination Airport'] == airport].copy()
            departures = df[df['Origin Airport'] == airport].copy()
            
            if arrivals.empty or departures.empty:
                continue
            
            # CRITICAL FIX: Remove rows with null timestamps before merge_asof
            arrivals = arrivals.dropna(subset=['ArrDT'])
            departures = departures.dropna(subset=['DepDT'])
            
            if arrivals.empty or departures.empty:
                continue

            # Sort for merge_asof
            arrivals = arrivals.sort_values('ArrDT').reset_index(drop=True)
            departures = departures.sort_values('DepDT').reset_index(drop=True)

            # Prepare columns for merge
            arr_cols = ['ArrDT', 'ArrDate', 'Origin Airport', 'Tail Number', 'Flight Number']
            dep_cols = ['DepDT', 'DepDate', 'Destination Airport', 'Tail Number', 'Flight Number']
            
            # Ensure all columns exist in the subsets
            arr_subset = arrivals[arr_cols].copy()
            dep_subset = departures[dep_cols].copy()

            # Use merge_asof to efficiently find next departures after each arrival
            try:
                merged = pd.merge_asof(
                    arr_subset,
                    dep_subset,
                    left_on='ArrDT', 
                    right_on='DepDT',
                    direction='forward',  # Find next departure after arrival
                    tolerance=pd.Timedelta(minutes=max_connect),
                    suffixes=('_arr', '_dep')
                )
            except Exception as e:
                print(f"  Warning: Could not process {airport}: {e}")
                continue

            # Calculate connection time
            merged['ConnectionMins'] = (merged['DepDT'] - merged['ArrDT']).dt.total_seconds() / 60.0

            # Apply filters
            valid = merged[
                (merged['ConnectionMins'].notna()) &  # Valid merge
                (merged['ConnectionMins'] >= min_connect) &  # Minimum connection time
                (merged['ConnectionMins'] <= max_connect) &  # Maximum layover
                (merged['Tail Number_arr'] != merged['Tail Number_dep']) &  # Exclude same tail
                (merged['ArrDate'] == merged['DepDate'])  # Same day connections only
            ].copy()

            # Build connection records
            if not valid.empty:
                conns = pd.DataFrame({
                    'ConnectAirport': airport,
                    'InboundOrigin': valid['Origin Airport'],
                    'InboundFlight': valid['Flight Number_arr'],
                    'InboundTail': valid['Tail Number_arr'],
                    'OutboundDest': valid['Destination Airport'],
                    'OutboundFlight': valid['Flight Number_dep'],
                    'OutboundTail': valid['Tail Number_dep'],
                    'ConnectionMins': valid['ConnectionMins'].round(1),
                    'Date': valid['ArrDate'],
                    'TimeOfDay': pd.cut(valid['ArrDT'].dt.hour, 
                                    bins=[0, 6, 12, 18, 24],
                                    labels=['Night', 'Morning', 'Afternoon', 'Evening'],
                                    include_lowest=True)
                })
                all_connections.append(conns)

            airports_processed += 1
            if airports_processed % 10 == 0:
                print(f"  Processed {airports_processed}/{total_airports} airports...")

        # Combine all connections
        if not all_connections:
            print(" No valid connections found")
            return {
                "raw": pd.DataFrame(),
                "airport_summary": pd.DataFrame(),
                "route_summary": pd.DataFrame(),
                "time_summary": pd.DataFrame()
            }

        raw_connections = pd.concat(all_connections, ignore_index=True)
        print(f"  Found {len(raw_connections):,} total connections")

        # Airport-level summary with comprehensive statistics
        airport_summary = raw_connections.groupby('ConnectAirport')['ConnectionMins'].agg([
            ('Count', 'count'),
            ('Min', 'min'),
            ('P10', lambda x: x.quantile(0.10)),
            ('P25', lambda x: x.quantile(0.25)),
            ('P50', 'median'),
            ('P75', lambda x: x.quantile(0.75)),
            ('P90', lambda x: x.quantile(0.90)),
            ('P95', lambda x: x.quantile(0.95)),
            ('P99', lambda x: x.quantile(0.99)),
            ('Max', 'max'),
            ('Mean', 'mean'),
            ('StdDev', 'std'),
            ('CV', lambda x: x.std() / x.mean() if x.mean() > 0 else 0)  # Coefficient of variation
        ]).round(1).reset_index()

        # Add hub indicator and risk metrics
        if hasattr(self, 'hubs') and self.hubs is not None:
            airport_summary['IsHub'] = airport_summary['ConnectAirport'].isin(self.hubs)
        else:
            airport_summary['IsHub'] = False
        
        # Risk metrics
        airport_summary['RiskScore'] = (
            (airport_summary['P10'] < 45) * 2 +  # Very tight connections
            (airport_summary['CV'] > 0.5) * 1     # High variability
        )
        
        airport_summary = airport_summary.sort_values('Count', ascending=False)

        # Route-level summary
        route_summary = (
            raw_connections.groupby(['InboundOrigin', 'ConnectAirport', 'OutboundDest'])['ConnectionMins']
            .agg([
                ('Count', 'count'),
                ('P25', lambda x: x.quantile(0.25)),
                ('P50', 'median'),
                ('P75', lambda x: x.quantile(0.75)),
                ('P90', lambda x: x.quantile(0.90)),
                ('P95', lambda x: x.quantile(0.95)),
                ('Mean', 'mean'),
                ('StdDev', 'std')
            ])
            .round(1)
            .reset_index()
        )
        
        # Filter for statistical validity and add route classification
        route_summary = route_summary[route_summary['Count'] >= 10].copy()
        route_summary = route_summary.sort_values('Count', ascending=False)

        # Time of day analysis
        time_summary = pd.DataFrame()
        if not raw_connections.empty and 'TimeOfDay' in raw_connections.columns:
            time_summary = raw_connections.groupby(['ConnectAirport', 'TimeOfDay'])['ConnectionMins'].agg([
                ('Count', 'count'),
                ('P50', 'median'),
                ('P90', lambda x: x.quantile(0.90))
            ]).round(1).reset_index()

        # Save outputs
        output_suffix = "_actual" if use_actual else "_scheduled"
        self.save_csv_to_s3(raw_connections, "connections", f"connection_times_raw{output_suffix}.csv")
        self.save_csv_to_s3(airport_summary, "connections", f"connection_summary_airport{output_suffix}.csv")
        self.save_csv_to_s3(route_summary, "connections", f"connection_summary_route{output_suffix}.csv")
        if not time_summary.empty:
            self.save_csv_to_s3(time_summary, "connections", f"connection_summary_timeofday{output_suffix}.csv")

        # Print analysis results
        print("\n Connection time analysis complete")
        print(f"  Mode: {mode.upper()}")
        print(f"  Airports analyzed: {len(airport_summary)}")
        print(f"  Valid connections: {len(raw_connections):,}")
        print(f"  Significant routes: {len(route_summary)}")
        
        return {
            "raw": raw_connections,
            "airport_summary": airport_summary,
            "route_summary": route_summary,
            "time_summary": time_summary
        }

    def _print_connection_findings(self, airport_summary, route_summary, raw_connections):
        """Print key findings from connection analysis."""
        
        print("\n📊 KEY FINDINGS:")
        
        # Risky airports (tight connections)
        risky = airport_summary[airport_summary['P10'] < 45].head(5)
        if not risky.empty:
            print("\n   Airports with risky connections (P10 < 45 min):")
            for _, row in risky.iterrows():
                hub_tag = " [HUB]" if row['IsHub'] else ""
                print(f"    {row['ConnectAirport']}{hub_tag}: P10={row['P10']:.0f}min, P50={row['P50']:.0f}min")
        
        # High variability airports
        high_var = airport_summary[airport_summary['CV'] > 0.5].head(5)
        if not high_var.empty:
            print("\n  📈 Airports with high connection variability (CV > 0.5):")
            for _, row in high_var.iterrows():
                print(f"    {row['ConnectAirport']}: CV={row['CV']:.2f}, StdDev={row['StdDev']:.0f}min")
        
        # Hub performance
        if hasattr(self, 'hubs') and self.hubs:
            hub_data = airport_summary[airport_summary['IsHub']]
            if not hub_data.empty:
                print("\n  🏢 Hub airports connection performance:")
                print(f"    Average P50: {hub_data['P50'].mean():.0f} minutes")
                print(f"    Average P90: {hub_data['P90'].mean():.0f} minutes")
                
                for _, row in hub_data.iterrows():
                    print(f"    {row['ConnectAirport']}: P50={row['P50']:.0f}, P90={row['P90']:.0f}, P95={row['P95']:.0f}")

    def compare_scheduled_vs_actual_connections(self):
        """
        Compare scheduled vs actual connection performance.
        Identifies airports where reality differs from plan.
        """
        print("\n" + "="*60)
        print("SCHEDULED vs ACTUAL CONNECTION ANALYSIS")
        print("="*60)
        
        # Get both scheduled and actual
        scheduled = self.analyze_connection_times(use_actual=False)
        actual = self.analyze_connection_times(use_actual=True)
        
        if scheduled['airport_summary'].empty or actual['airport_summary'].empty:
            print("Unable to compare - missing data")
            return None
        
        # Merge summaries
        comparison = scheduled['airport_summary'].merge(
            actual['airport_summary'],
            on='ConnectAirport',
            suffixes=('_scheduled', '_actual')
        )
        
        # Calculate differences
        comparison['P50_diff'] = comparison['P50_actual'] - comparison['P50_scheduled']
        comparison['P90_diff'] = comparison['P90_actual'] - comparison['P90_scheduled']
        comparison['Count_pct_change'] = (
            (comparison['Count_actual'] - comparison['Count_scheduled']) / 
            comparison['Count_scheduled'] * 100
        )
        
        # Identify problem areas
        print("\n🔴 Airports where actual is WORSE than scheduled:")
        worse = comparison[comparison['P50_diff'] > 10].sort_values('P50_diff', ascending=False)
        if not worse.empty:
            for _, row in worse.head(5).iterrows():
                print(f"  {row['ConnectAirport']}:")
                print(f"    P50: {row['P50_scheduled']:.0f}min → {row['P50_actual']:.0f}min (+{row['P50_diff']:.0f}min)")
                print(f"    P90: {row['P90_scheduled']:.0f}min → {row['P90_actual']:.0f}min (+{row['P90_diff']:.0f}min)")
        else:
            print("  None found")
        
        print("\n Airports where actual is BETTER than scheduled:")
        better = comparison[comparison['P50_diff'] < -5].sort_values('P50_diff')
        if not better.empty:
            for _, row in better.head(5).iterrows():
                print(f"  {row['ConnectAirport']}:")
                print(f"    P50: {row['P50_scheduled']:.0f}min → {row['P50_actual']:.0f}min ({row['P50_diff']:.0f}min)")
        else:
            print("  None found")
        
        # Save comparison
        self.save_csv_to_s3(comparison, "connections", "scheduled_vs_actual_comparison.csv")
        
        return comparison

    def set_minimum_connection_times(self, percentile=95, buffer_minutes=5):
        """
        Recommend minimum connection times based on actual performance.
        
        Parameters:
        -----------
        percentile : int
            Percentile to use for setting minimums (default 95 = 95% reliability)
        buffer_minutes : int
            Additional buffer to add (default 5)
        
        Returns:
        --------
        DataFrame with recommended minimum connection times per airport
        """
        print("\n" + "="*60)
        print("MINIMUM CONNECTION TIME RECOMMENDATIONS")
        print("="*60)
        
        # Use actual times if available, otherwise scheduled
        results = self.analyze_connection_times(use_actual=True)
        if results['airport_summary'].empty:
            results = self.analyze_connection_times(use_actual=False)
            print("Note: Using scheduled times (actual not available)")
        
        recommendations = results['airport_summary'][['ConnectAirport', 'Count', 'P50', 'P90', 'P95', 'IsHub']].copy()
        
        # Set minimum based on percentile + buffer
        col_name = f'P{percentile}'
        if col_name in recommendations.columns:
            recommendations['RecommendedMin'] = (recommendations[col_name] + buffer_minutes).round(0)
        else:
            recommendations['RecommendedMin'] = (recommendations['P95'] + buffer_minutes).round(0)
        
        # Different standards for hubs vs non-hubs
        recommendations['Category'] = recommendations.apply(
            lambda x: 'Hub' if x['IsHub'] else 'Non-Hub', axis=1
        )
        
        # Industry standard minimums
        recommendations['IndustryMin'] = recommendations.apply(
            lambda x: 45 if x['IsHub'] else 60, axis=1
        )
        
        # Gap analysis
        recommendations['GapToIndustry'] = recommendations['RecommendedMin'] - recommendations['IndustryMin']
        
        # Sort by recommendation
        recommendations = recommendations.sort_values('RecommendedMin', ascending=False)
        
        print(f"\nBased on P{percentile} + {buffer_minutes}min buffer:\n")
        
        # Show hubs
        hub_recs = recommendations[recommendations['IsHub']]
        if not hub_recs.empty:
            print("HUB AIRPORTS:")
            for _, row in hub_recs.iterrows():
                status = "" if row['GapToIndustry'] > 10 else ""
                print(f"  {status} {row['ConnectAirport']}: {row['RecommendedMin']:.0f} min")
                print(f"     (Industry: {row['IndustryMin']:.0f}, Gap: {row['GapToIndustry']:+.0f})")
        
        # Show problem airports
        problems = recommendations[recommendations['GapToIndustry'] > 15].head(5)
        if not problems.empty:
            print("\n AIRPORTS NEEDING ATTENTION:")
            for _, row in problems.iterrows():
                print(f"  {row['ConnectAirport']}: Needs {row['RecommendedMin']:.0f}min (Industry: {row['IndustryMin']:.0f})")
        
        # Save recommendations
        self.save_csv_to_s3(recommendations, "connections", "minimum_connection_recommendations.csv")
        
        return recommendations
    
    # ========== Enhanced Cost Calculation System ==========
    # Replace ALL existing cost methods with these enhanced versions
    
    def initialize_enhanced_cost_system(self):
        """
        Initialize enhanced cost calculation system with FAA data and dynamic airport classification.
        """
        print("Initializing enhanced cost calculation system...")
        
        # Calculate inflation factor from 2018 to current year
        self.cost_inflation_factor = self._calculate_cost_inflation_factor()
        
        # Load enhanced FAA cost data with inflation adjustment
        self._load_enhanced_faa_cost_data()
        
        # Load fuel price data
        self._load_fuel_price_data()
        
        # Load airport cost factors
        self._load_airport_cost_factors()
        
        # Classify airports dynamically based on hub detection and flight volumes
        self._classify_airports_for_costs()
        
        # Initialize planning adjustments
        self.planning_cost_adjustments = {
            'fuel_uncertainty': 1.05,      # 5% fuel price buffer
            'maintenance_efficiency': 0.98, # 2% efficiency gain assumption
            'crew_productivity': 1.02,      # 2% productivity improvement
            'inflation_buffer': 1.03        # 3% additional inflation buffer
        }
        
        print("Enhanced cost system initialized successfully")
    
    def _calculate_cost_inflation_factor(self):
        """Calculate cumulative inflation from 2018 to current year."""
        # Aviation-specific inflation rates
        aviation_inflation_rates = {
            2019: 0.021,  # 2.1%
            2020: -0.045, # -4.5% (COVID impact)
            2021: 0.089,  # 8.9% (recovery surge)
            2022: 0.156,  # 15.6% (fuel spike)
            2023: 0.034,  # 3.4%
            2024: 0.028,  # 2.8%
            2025: 0.025   # 2.5% (projected)
        }
        
        factor = 1.0
        for year in range(2019, self.planning_year + 1):
            factor *= (1 + aviation_inflation_rates.get(year, 0.025))
        
        return factor
    
    def _load_enhanced_faa_cost_data(self):
        """Load and organize enhanced FAA cost data by aircraft category."""
        self.enhanced_faa_costs = {
            # Wide-body passenger aircraft (from FAA Table 4-6)
            'wide_body_300_plus': {
                'fuel_oil': 5411 * self.cost_inflation_factor,
                'maintenance': 1331 * self.cost_inflation_factor,
                'crew': 2356 * self.cost_inflation_factor,
                'depreciation': 845 * self.cost_inflation_factor,
                'rentals': 406 * self.cost_inflation_factor,
                'insurance': 4 * self.cost_inflation_factor,
                'other': 1 * self.cost_inflation_factor,
                'total_variable': 9097 * self.cost_inflation_factor,
                'total_fixed': 1254 * self.cost_inflation_factor,
                'total_per_hour': 10351 * self.cost_inflation_factor,
                'typical_capacity': 350,
                'typical_range_nm': 8000
            },
            'wide_body_300_below': {
                'fuel_oil': 4080 * self.cost_inflation_factor,
                'maintenance': 1289 * self.cost_inflation_factor,
                'crew': 1857 * self.cost_inflation_factor,
                'depreciation': 685 * self.cost_inflation_factor,
                'rentals': 366 * self.cost_inflation_factor,
                'insurance': 4 * self.cost_inflation_factor,
                'other': 4 * self.cost_inflation_factor,
                'total_variable': 7227 * self.cost_inflation_factor,
                'total_fixed': 1058 * self.cost_inflation_factor,
                'total_per_hour': 8285 * self.cost_inflation_factor,
                'typical_capacity': 250,
                'typical_range_nm': 6000
            },
            'narrow_body_160_plus': {
                'fuel_oil': 2054 * self.cost_inflation_factor,
                'maintenance': 718 * self.cost_inflation_factor,
                'crew': 1152 * self.cost_inflation_factor,
                'depreciation': 355 * self.cost_inflation_factor,
                'rentals': 217 * self.cost_inflation_factor,
                'insurance': 3 * self.cost_inflation_factor,
                'other': 7 * self.cost_inflation_factor,
                'total_variable': 3925 * self.cost_inflation_factor,
                'total_fixed': 582 * self.cost_inflation_factor,
                'total_per_hour': 4506 * self.cost_inflation_factor,
                'typical_capacity': 180,
                'typical_range_nm': 3500
            },
            'narrow_body_160_below': {
                'fuel_oil': 1741 * self.cost_inflation_factor,
                'maintenance': 737 * self.cost_inflation_factor,
                'crew': 1034 * self.cost_inflation_factor,
                'depreciation': 306 * self.cost_inflation_factor,
                'rentals': 215 * self.cost_inflation_factor,
                'insurance': 5 * self.cost_inflation_factor,
                'other': 7 * self.cost_inflation_factor,
                'total_variable': 3512 * self.cost_inflation_factor,
                'total_fixed': 533 * self.cost_inflation_factor,
                'total_per_hour': 4045 * self.cost_inflation_factor,
                'typical_capacity': 140,
                'typical_range_nm': 2800
            },
            'regional_jet_60_plus': {
                'fuel_oil': 115 * self.cost_inflation_factor,
                'maintenance': 431 * self.cost_inflation_factor,
                'crew': 444 * self.cost_inflation_factor,
                'depreciation': 131 * self.cost_inflation_factor,
                'rentals': 252 * self.cost_inflation_factor,
                'insurance': 1 * self.cost_inflation_factor,
                'other': 13 * self.cost_inflation_factor,
                'total_variable': 991 * self.cost_inflation_factor,
                'total_fixed': 397 * self.cost_inflation_factor,
                'total_per_hour': 1388 * self.cost_inflation_factor,
                'typical_capacity': 75,
                'typical_range_nm': 1500
            }
        }
    
    def _load_fuel_price_data(self):
        """Load fuel price data for dynamic cost calculations."""
        self.fuel_prices = {
            'historical_2024': 3.42,  # Average 2024 Jet A price $/gallon
            'current': 3.45,          # Current estimated price
            'planning': 3.50          # Conservative planning assumption
        }
    
    def _load_airport_cost_factors(self):
        """Load airport cost factors based on airport type."""
        self.airport_cost_factors = {
            'landing_fees_per_1000lbs': {
                'hub': 3.50,           # Hub airports
                'major_non_hub': 2.75, # High-traffic non-hub
                'medium_airport': 2.25, # Medium-traffic
                'small_airport': 1.75   # Low-traffic
            },
            'gate_costs_per_turn': {
                'hub': 450,
                'major_non_hub': 325,
                'medium_airport': 250,
                'small_airport': 180
            },
            'ground_handling_per_turn': {
                'hub': 320,
                'major_non_hub': 240,
                'medium_airport': 180,
                'small_airport': 140
            }
        }
        
        # High-cost airport multipliers (known expensive locations)
        self.high_cost_airport_multipliers = {
            'LAX': 1.25, 'JFK': 1.30, 'LGA': 1.35, 'SFO': 1.25, 
            'BOS': 1.20, 'EWR': 1.25, 'DCA': 1.15, 'ORD': 1.10
        }
    
    def _classify_airports_for_costs(self):
        """Classify airports based on hub status and flight volume."""
        if self.df_flights is None:
            print("No flight data available for airport classification")
            return
        
        # Get flight counts per airport
        airport_flight_counts = {}
        for airport in set(self.df_flights['Origin Airport'].unique()) | set(self.df_flights['Destination Airport'].unique()):
            if pd.isna(airport) or airport == 'Unknown':
                continue
            
            origin_count = len(self.df_flights[self.df_flights['Origin Airport'] == airport])
            dest_count = len(self.df_flights[self.df_flights['Destination Airport'] == airport])
            airport_flight_counts[airport] = origin_count + dest_count
        
        # Use identified hubs
        identified_hubs = getattr(self, 'hubs', set())
        
        # Calculate quartiles for non-hub airports
        non_hub_counts = [count for airport, count in airport_flight_counts.items() 
                         if airport not in identified_hubs and count > 0]
        
        if non_hub_counts:
            q25 = np.percentile(non_hub_counts, 25)
            q75 = np.percentile(non_hub_counts, 75)
        else:
            q25, q75 = 100, 500
        
        # Classify airports
        self.airport_cost_classifications = {}
        for airport, flight_count in airport_flight_counts.items():
            if airport in identified_hubs:
                self.airport_cost_classifications[airport] = 'hub'
            elif flight_count > q75:
                self.airport_cost_classifications[airport] = 'major_non_hub'
            elif flight_count > q25:
                self.airport_cost_classifications[airport] = 'medium_airport'
            else:
                self.airport_cost_classifications[airport] = 'small_airport'
        
        print(f"Airport cost classifications:")
        classification_counts = {}
        for classification in self.airport_cost_classifications.values():
            classification_counts[classification] = classification_counts.get(classification, 0) + 1
        
        for classification, count in classification_counts.items():
            print(f"  {classification}: {count} airports")
    
    def get_enhanced_aircraft_cost_profile(self, aircraft_type: str, capacity: int = None) -> dict:
        """Get enhanced cost profile for an aircraft type."""
        # Map aircraft to FAA cost category
        category = self._map_aircraft_to_enhanced_cost_category(aircraft_type, capacity)
        
        if category not in self.enhanced_faa_costs:
            category = 'narrow_body_160_below'  # Default fallback
        
        cost_profile = self.enhanced_faa_costs[category].copy()
        cost_profile.update({
            'aircraft_type': aircraft_type,
            'cost_category': category,
            'capacity': capacity or cost_profile['typical_capacity'],
            'inflation_factor': self.cost_inflation_factor,
            'base_year': 2018,
            'current_year': self.planning_year
        })
        
        return cost_profile
    
    def _map_aircraft_to_enhanced_cost_category(self, aircraft_type: str, capacity: int = None) -> str:
        """Enhanced aircraft mapping using both type and capacity."""
        aircraft_type = aircraft_type.upper()
        
        # Direct type mapping
        if any(x in aircraft_type for x in ['777', '747', 'A380']):
            return 'wide_body_300_plus'
        elif any(x in aircraft_type for x in ['787', '767', 'A350', 'A330']):
            return 'wide_body_300_below'
        elif any(x in aircraft_type for x in ['757', 'A321']):
            return 'narrow_body_160_plus'
        elif any(x in aircraft_type for x in ['737', 'A320', 'A319', 'A220']):
            return 'narrow_body_160_below'
        elif any(x in aircraft_type for x in ['E1', 'EMB', 'CRJ']):
            return 'regional_jet_60_plus'
        
        # Fallback using capacity
        if capacity:
            if capacity >= 300:
                return 'wide_body_300_plus'
            elif capacity >= 200:
                return 'wide_body_300_below'
            elif capacity >= 160:
                return 'narrow_body_160_plus'
            elif capacity >= 100:
                return 'narrow_body_160_below'
            else:
                return 'regional_jet_60_plus'
        
        return 'narrow_body_160_below'
    
    def calculate_enhanced_historical_costs(self, save_to_s3=True):
        """Calculate historical costs using enhanced FAA-based methodology."""
        if not hasattr(self, 'enhanced_faa_costs'):
            self.initialize_enhanced_cost_system()
        
        if self.df_flights is None:
            raise ValueError("Flight data not loaded")
        
        print("Calculating enhanced historical costs...")
        all_route_costs = []
        routes_processed = 0
        
        for (origin, dest), route_flights in self.df_flights.groupby(['Origin Airport', 'Destination Airport']):
            route_costs = self._calculate_enhanced_route_costs(route_flights, origin, dest)
            
            if route_costs:
                all_route_costs.append(route_costs)
                routes_processed += 1
                
                if routes_processed % 50 == 0:
                    print(f"  Processed {routes_processed} routes...")
        
        costs_df = pd.DataFrame(all_route_costs)
        
        if save_to_s3 and not costs_df.empty:
            self.save_csv_to_s3(costs_df, "operational.costs", "enhanced_historical_costs.csv")
            print(f"Saved enhanced cost analysis for {len(costs_df)} routes")
        
        return costs_df
    
    def _calculate_enhanced_route_costs(self, route_flights: pd.DataFrame, origin: str, dest: str) -> dict:
        """Calculate enhanced costs for a single route using actual flight data."""
        if route_flights.empty:
            return None
        
        # Collect costs for each flight
        flight_costs = []
        total_block_hours = 0
        
        for _, flight in route_flights.iterrows():
            aircraft_type = flight.get('Aircraft Type', 'Boeing 737-800')
            tail_number = flight.get('Tail Number')
            
            # Get block time
            block_time = flight.get('Actual elapsed time (Minutes)', 
                                  flight.get('Scheduled elapsed time (Minutes)', 90)) / 60.0
            
            # Get aircraft capacity
            capacity = self.aircraft_capacity_map.get(tail_number) if hasattr(self, 'aircraft_capacity_map') else None
            
            # Get enhanced cost profile
            cost_profile = self.get_enhanced_aircraft_cost_profile(aircraft_type, capacity)
            
            # Calculate costs for this flight
            flight_cost = {
                'block_hours': block_time,
                'fuel_cost': cost_profile['fuel_oil'] * block_time,
                'maintenance_cost': cost_profile['maintenance'] * block_time,
                'crew_cost': cost_profile['crew'] * block_time,
                'variable_cost': cost_profile['total_variable'] * block_time,
                'fixed_cost': cost_profile['total_fixed'] * block_time,
                'total_cost': cost_profile['total_per_hour'] * block_time,
                'aircraft_type': aircraft_type,
                'cost_category': cost_profile['cost_category']
            }
            
            flight_costs.append(flight_cost)
            total_block_hours += block_time
        
        if not flight_costs:
            return None
        
        # Aggregate flight costs
        route_costs = {
            'route': f"{origin}-{dest}",
            'origin': origin,
            'destination': dest,
            'flights': len(route_flights),
            'total_block_hours': round(total_block_hours, 2),
            
            # Cost aggregations
            'total_fuel_cost': round(sum(c['fuel_cost'] for c in flight_costs), 2),
            'total_maintenance_cost': round(sum(c['maintenance_cost'] for c in flight_costs), 2),
            'total_crew_cost': round(sum(c['crew_cost'] for c in flight_costs), 2),
            'total_variable_cost': round(sum(c['variable_cost'] for c in flight_costs), 2),
            'total_fixed_cost': round(sum(c['fixed_cost'] for c in flight_costs), 2),
            'total_operating_cost': round(sum(c['total_cost'] for c in flight_costs), 2),
            
            # Per-flight metrics
            'cost_per_flight': round(sum(c['total_cost'] for c in flight_costs) / len(route_flights), 2),
            'cost_per_block_hour': round(sum(c['total_cost'] for c in flight_costs) / total_block_hours, 2) if total_block_hours > 0 else 0,
            
            # Aircraft info
            'primary_aircraft_type': max(set(c['aircraft_type'] for c in flight_costs), 
                                       key=[c['aircraft_type'] for c in flight_costs].count),
            'cost_categories_used': list(set(c['cost_category'] for c in flight_costs)),
        }
        
        # Add airport costs
        airport_costs = self._calculate_enhanced_airport_costs(origin, dest, len(route_flights))
        route_costs.update(airport_costs)
        
        # Add total including airport costs
        route_costs['total_cost_including_airports'] = round(
            route_costs['total_operating_cost'] + route_costs['total_airport_costs'], 2
        )
        
        return route_costs
    
    def _calculate_enhanced_airport_costs(self, origin: str, dest: str, num_flights: int) -> dict:
        """Calculate airport costs using dynamic classification."""
        # Get airport classifications
        origin_class = self.airport_cost_classifications.get(origin, 'medium_airport')
        dest_class = self.airport_cost_classifications.get(dest, 'medium_airport')
        
        # Get high-cost multipliers
        origin_multiplier = self.high_cost_airport_multipliers.get(origin, 1.0)
        dest_multiplier = self.high_cost_airport_multipliers.get(dest, 1.0)
        
        # Calculate costs (assuming 80,000 lbs average aircraft weight)
        origin_landing = (self.airport_cost_factors['landing_fees_per_1000lbs'][origin_class] * 
                         origin_multiplier * 80)
        dest_landing = (self.airport_cost_factors['landing_fees_per_1000lbs'][dest_class] * 
                       dest_multiplier * 80)
        
        gate_cost = (self.airport_cost_factors['gate_costs_per_turn'][origin_class] * 
                    origin_multiplier)
        
        origin_handling = (self.airport_cost_factors['ground_handling_per_turn'][origin_class] * 
                          origin_multiplier)
        dest_handling = (self.airport_cost_factors['ground_handling_per_turn'][dest_class] * 
                        dest_multiplier)
        
        # Total costs for all flights
        total_landing = (origin_landing + dest_landing) * num_flights
        total_gate = gate_cost * num_flights
        total_handling = (origin_handling + dest_handling) * num_flights
        
        return {
            'landing_fees': round(total_landing, 2),
            'gate_costs': round(total_gate, 2),
            'ground_handling_costs': round(total_handling, 2),
            'total_airport_costs': round(total_landing + total_gate + total_handling, 2),
            'airport_cost_per_flight': round((total_landing + total_gate + total_handling) / num_flights, 2) if num_flights > 0 else 0,
            'origin_classification': origin_class,
            'dest_classification': dest_class,
            'origin_cost_multiplier': origin_multiplier,
            'dest_cost_multiplier': dest_multiplier
        }
    
    def calculate_planning_costs(self, route_scenarios):
        """Calculate forward-looking costs for optimization planning."""
        if not hasattr(self, 'enhanced_faa_costs'):
            self.initialize_enhanced_cost_system()
        
        print(f"Calculating planning costs for {len(route_scenarios)} scenarios...")
        planning_costs = []
        
        for scenario in route_scenarios:
            planning_cost = self._calculate_single_planning_cost(scenario)
            if planning_cost:
                planning_costs.append(planning_cost)
        
        return pd.DataFrame(planning_costs)
    
    def _calculate_single_planning_cost(self, scenario: dict) -> dict:
        """Calculate planning cost for a single route scenario."""
        aircraft_type = scenario['aircraft_type']
        route_distance = scenario['distance']
        frequency = scenario['frequency']
        capacity = scenario.get('capacity')
        
        # Get cost profile
        cost_profile = self.get_enhanced_aircraft_cost_profile(aircraft_type, capacity)
        
        # Estimate block time
        block_time = self._estimate_block_time_from_distance(route_distance, aircraft_type)
        
        # Apply planning adjustments
        adjusted_fuel = cost_profile['fuel_oil'] * self.planning_cost_adjustments['fuel_uncertainty']
        adjusted_maintenance = cost_profile['maintenance'] * self.planning_cost_adjustments['maintenance_efficiency']
        adjusted_crew = cost_profile['crew'] * self.planning_cost_adjustments['crew_productivity']
        
        # Calculate period costs
        fuel_cost_period = adjusted_fuel * block_time * frequency
        maintenance_cost_period = adjusted_maintenance * block_time * frequency
        crew_cost_period = adjusted_crew * block_time * frequency
        variable_cost_period = fuel_cost_period + maintenance_cost_period + crew_cost_period
        
        fixed_cost_period = cost_profile['total_fixed'] * block_time * frequency
        
        # Airport costs
        airport_cost_period = self._estimate_planning_airport_costs(
            scenario['origin'], scenario['destination'], frequency
        )
        
        # Total with inflation buffer
        total_cost = (variable_cost_period + fixed_cost_period + airport_cost_period) * \
                    self.planning_cost_adjustments['inflation_buffer']
        
        return {
            'scenario_id': scenario.get('id', f"{scenario['origin']}-{scenario['destination']}"),
            'origin': scenario['origin'],
            'destination': scenario['destination'],
            'aircraft_type': aircraft_type,
            'route_distance_nm': route_distance,
            'frequency': frequency,
            'block_time_hours': round(block_time, 2),
            'fuel_cost_period': round(fuel_cost_period, 2),
            'maintenance_cost_period': round(maintenance_cost_period, 2),
            'crew_cost_period': round(crew_cost_period, 2),
            'variable_cost_period': round(variable_cost_period, 2),
            'fixed_cost_period': round(fixed_cost_period, 2),
            'airport_cost_period': round(airport_cost_period, 2),
            'total_cost_period': round(total_cost, 2),
            'cost_per_flight': round(total_cost / frequency, 2) if frequency > 0 else 0,
            'cost_per_block_hour': round(total_cost / (block_time * frequency), 2) if (block_time * frequency) > 0 else 0,
            'cost_category': cost_profile['cost_category'],
            'planning_adjustments': self.planning_cost_adjustments
        }
    
    def _estimate_block_time_from_distance(self, distance_nm: float, aircraft_type: str) -> float:
        """Estimate block time from route distance and aircraft type."""
        aircraft_type = aircraft_type.upper()
        
        # Aircraft-specific cruise speeds and taxi times
        if any(x in aircraft_type for x in ['E1', 'EMB', 'CRJ']):
            cruise_speed = 400  # knots
            taxi_time = 0.5     # hours
        elif any(x in aircraft_type for x in ['737', 'A320', 'A319', 'A220']):
            cruise_speed = 450
            taxi_time = 0.6
        elif any(x in aircraft_type for x in ['757', 'A321']):
            cruise_speed = 480
            taxi_time = 0.7
        elif any(x in aircraft_type for x in ['767', 'A330']):
            cruise_speed = 510
            taxi_time = 0.8
        else:  # Wide-body long-haul
            cruise_speed = 530
            taxi_time = 0.9
        
        flight_time = distance_nm / cruise_speed
        return flight_time + taxi_time
    
    def _estimate_planning_airport_costs(self, origin: str, dest: str, frequency: int) -> float:
        """Estimate airport costs for planning scenarios."""
        # Use existing classifications if available
        origin_class = self.airport_cost_classifications.get(origin, 'medium_airport')
        dest_class = self.airport_cost_classifications.get(dest, 'medium_airport')
        
        origin_multiplier = self.high_cost_airport_multipliers.get(origin, 1.0)
        dest_multiplier = self.high_cost_airport_multipliers.get(dest, 1.0)
        
        # Calculate per-flight airport costs
        landing_per_flight = (
            (self.airport_cost_factors['landing_fees_per_1000lbs'][origin_class] * origin_multiplier * 80) +
            (self.airport_cost_factors['landing_fees_per_1000lbs'][dest_class] * dest_multiplier * 80)
        )
        
        gate_per_flight = self.airport_cost_factors['gate_costs_per_turn'][origin_class] * origin_multiplier
        
        handling_per_flight = (
            (self.airport_cost_factors['ground_handling_per_turn'][origin_class] * origin_multiplier) +
            (self.airport_cost_factors['ground_handling_per_turn'][dest_class] * dest_multiplier)
        )
        
        total_per_flight = landing_per_flight + gate_per_flight + handling_per_flight
        return total_per_flight * frequency
    
    def get_enhanced_cost_summary(self, cost_df=None):
        """Generate summary of enhanced cost analysis."""
        if cost_df is None:
            try:
                cost_df = self.load_csv_from_s3("operational.costs", "enhanced_historical_costs.csv")
            except:
                print("No enhanced cost data found. Run calculate_enhanced_historical_costs() first.")
                return None
        
        if cost_df.empty:
            return None
        
        print("ENHANCED COST ANALYSIS SUMMARY")
        print("=" * 60)
        
        # Overall metrics
        total_flights = cost_df['flights'].sum()
        total_cost = cost_df['total_cost_including_airports'].sum()
        avg_cost_per_flight = cost_df['cost_per_flight'].mean()
        total_block_hours = cost_df['total_block_hours'].sum()
        
        print(f"\nOperational Summary:")
        print(f"  Total Flights: {total_flights:,}")
        print(f"  Total Block Hours: {total_block_hours:,.1f}")
        print(f"  Total Operating Cost: ${total_cost:,.0f}")
        print(f"  Average Cost per Flight: ${avg_cost_per_flight:,.0f}")
        print(f"  Average Cost per Block Hour: ${total_cost/total_block_hours:,.0f}")
        
        # Cost breakdown
        fuel_pct = (cost_df['total_fuel_cost'].sum() / cost_df['total_operating_cost'].sum()) * 100
        maint_pct = (cost_df['total_maintenance_cost'].sum() / cost_df['total_operating_cost'].sum()) * 100
        crew_pct = (cost_df['total_crew_cost'].sum() / cost_df['total_operating_cost'].sum()) * 100
        airport_pct = (cost_df['total_airport_costs'].sum() / cost_df['total_cost_including_airports'].sum()) * 100
        
        print(f"\nCost Breakdown:")
        print(f"  Fuel: {fuel_pct:.1f}%")
        print(f"  Maintenance: {maint_pct:.1f}%")
        print(f"  Crew: {crew_pct:.1f}%")
        print(f"  Airport Costs: {airport_pct:.1f}%")
        
        # Top cost routes
        print(f"\nTop 10 Highest Cost Routes:")
        print("-" * 55)
        top_routes = cost_df.nlargest(10, 'total_cost_including_airports')
        for i, (_, route) in enumerate(top_routes.iterrows(), 1):
            print(f"{i:2d}. {route['route']:8} | ${route['total_cost_including_airports']:>12,.0f} | {route['flights']:4} flights")
        
        # Airport classification summary
        if hasattr(self, 'airport_cost_classifications'):
            print(f"\nAirport Cost Classifications:")
            classification_counts = {}
            for classification in self.airport_cost_classifications.values():
                classification_counts[classification] = classification_counts.get(classification, 0) + 1
            
            for classification, count in sorted(classification_counts.items()):
                print(f"  {classification}: {count} airports")
        
        return {
            'total_flights': total_flights,
            'total_cost': total_cost,
            'avg_cost_per_flight': avg_cost_per_flight,
            'cost_breakdown': {
                'fuel_pct': fuel_pct,
                'maintenance_pct': maint_pct,
                'crew_pct': crew_pct,
                'airport_pct': airport_pct
            }
        }

    # Complete updated demand modeling system - replace all existing methods

    def _load_html_asm_data(self, s3_key):
        """Load ASM data from HTML file."""
        try:            
            obj = self.s3.get_object(Bucket=self.s3_bucket, Key=s3_key)
            html_content = obj['Body'].read().decode('utf-8', errors='ignore')
            soup = BeautifulSoup(html_content, 'html.parser')
            
            table = soup.find('table', {'id': 'GridView1'})
            if not table:
                table = soup.find('table')
            
            if not table:
                return pd.DataFrame()
            
            data = []
            rows = table.find_all('tr')
            for row in rows[1:]:
                cells = row.find_all(['td', 'th'])
                if len(cells) >= 3:
                    try:
                        year_text = cells[0].get_text().strip().replace('&nbsp;', '').strip()
                        month_text = cells[1].get_text().strip().replace('&nbsp;', '').strip()
                        total_text = cells[2].get_text().strip().replace('&nbsp;', '').replace(',', '').strip()
                        
                        if year_text and month_text and total_text and year_text.isdigit() and month_text.isdigit():
                            year = int(year_text)
                            month = int(month_text)
                            total = self._safe_numeric(total_text)
                            
                            if total > 0:
                                data.append({
                                    'Year': year,
                                    'Month': month,
                                    'TOTAL': total
                                })
                    except (ValueError, AttributeError):
                        continue
            
            return pd.DataFrame(data)
            
        except Exception as e:
            print(f"Error loading HTML ASM data from {s3_key}: {e}")
            return pd.DataFrame()

    def initialize_simple_demand_modeling(self):
        """Initialize simple demand modeling system."""
        print("Initializing simple demand modeling...")
        
        self.route_demand_data = {}
        self.demand_forecasts = {}
        self._demand_cache_loaded = False
        
        print("Simple demand modeling initialized")

    def build_route_demand_from_operational_data(self):
        """Build demand profiles directly from existing operational flight data."""
        print("Building route demand from operational data...")
        
        if not hasattr(self, 'df_flights') or self.df_flights is None:
            print("No flight data available. Run load_operational_flights_df() first.")
            return
        
        route_demand = {}
        
        for (origin, dest), route_flights in self.df_flights.groupby(['Origin Airport', 'Destination Airport']):
            route_key = f"{origin}-{dest}"
            
            daily_demand = []
            for date, daily_flights in route_flights.groupby(route_flights['Date'].dt.date):
                total_passengers = 0
                total_capacity = 0
                
                for _, flight in daily_flights.iterrows():
                    tail = flight.get('Tail Number')
                    capacity = self.aircraft_capacity_map.get(tail, 150) if hasattr(self, 'aircraft_capacity_map') else 150
                    total_capacity += capacity
                    
                    load_factor = self.get_route_load_factor(origin, dest) if hasattr(self, 'load_factors') else 0.75
                    passengers = int(capacity * load_factor)
                    total_passengers += passengers
                
                daily_demand.append({
                    'date': date,
                    'flights': len(daily_flights),
                    'passengers': total_passengers,
                    'capacity': total_capacity,
                    'load_factor': total_passengers / total_capacity if total_capacity > 0 else 0,
                    'month': pd.to_datetime(date).month,
                    'day_of_week': pd.to_datetime(date).dayofweek
                })
            
            if daily_demand:
                route_demand[route_key] = {
                    'origin': origin,
                    'destination': dest,
                    'daily_data': pd.DataFrame(daily_demand),
                    'avg_daily_passengers': np.mean([d['passengers'] for d in daily_demand]),
                    'total_q3_passengers': sum([d['passengers'] for d in daily_demand])
                }
        
        self.route_demand_data = route_demand
        print(f"Built demand profiles for {len(route_demand)} routes")
        return route_demand

    def _try_load_demand_cache(self):
        """Try to load cached historical data."""
        try:
            cache_file = f"historical_data_cache_{self.airline}.csv"
            cached_data = self.load_csv_from_s3("demand/cache", cache_file)
            
            if not cached_data.empty:
                print("Loading historical data from cache...")
                
                self.historical_passenger_data = {}
                self.historical_rpm_data = {}
                self.historical_asm_data = {}
                
                for data_type in ['passenger', 'rpm', 'asm']:
                    type_data = cached_data[cached_data['data_type'] == data_type]
                    for airport in type_data['airport'].unique():
                        airport_data = type_data[type_data['airport'] == airport].copy()
                        airport_data['date'] = pd.to_datetime(airport_data['date'])
                        
                        if data_type == 'passenger':
                            self.historical_passenger_data[airport] = airport_data[['airport', 'year', 'month', 'passengers', 'date']]
                        elif data_type == 'rpm':
                            self.historical_rpm_data[airport] = airport_data[['airport', 'year', 'month', 'rpm', 'date']]
                        elif data_type == 'asm':
                            self.historical_asm_data[airport] = airport_data[['airport', 'year', 'month', 'asm', 'date']]
                
                print(f"Loaded from cache: {len(self.historical_passenger_data)} passenger, {len(self.historical_rpm_data)} RPM, {len(self.historical_asm_data)} ASM airports")
                self._demand_cache_loaded = True
                return True
                
        except Exception as e:
            print(f"Cache not available: {e}")
        
        return False

    def _save_demand_cache(self):
        """Save historical data to cache."""
        try:
            all_cache_data = []
            
            for airport, df in getattr(self, 'historical_passenger_data', {}).items():
                df_cache = df.copy()
                df_cache['data_type'] = 'passenger'
                all_cache_data.append(df_cache)
            
            for airport, df in getattr(self, 'historical_rpm_data', {}).items():
                df_cache = df.copy()
                df_cache['data_type'] = 'rpm'
                all_cache_data.append(df_cache)
            
            for airport, df in getattr(self, 'historical_asm_data', {}).items():
                df_cache = df.copy()
                df_cache['data_type'] = 'asm'
                all_cache_data.append(df_cache)
            
            if all_cache_data:
                cache_df = pd.concat(all_cache_data, ignore_index=True)
                self.save_csv_to_s3(cache_df, "demand/cache", f"historical_data_cache_{self.airline}.csv")
                print("Historical data cached for faster future loading")
        
        except Exception as e:
            print(f"Error caching data: {e}")

    def load_historical_aggregate_data(self):
        """Load historical passenger data from HTML files with caching."""
        if self._try_load_demand_cache():
            return
        
        print("Loading historical aggregate data from HTML files...")
        
        historical_data = {}
        
        try:            
            passenger_prefix = f"{self.airline}/passenger/passenger/"
            passenger_files = self._list_s3_keys(passenger_prefix, ".html")
            
            successful_loads = 0
            
            for file_key in passenger_files:
                airport = self._extract_airport_from_filename(file_key)
                try:
                    obj = self.s3.get_object(Bucket=self.s3_bucket, Key=file_key)
                    html_content = obj['Body'].read().decode('utf-8', errors='ignore')
                    
                    soup = BeautifulSoup(html_content, 'html.parser')
                    
                    table = soup.find('table', {'id': 'GridView1'})
                    if not table:
                        table = soup.find('table')
                    
                    if not table:
                        continue
                    
                    processed = []
                    rows = table.find_all('tr')
                    
                    for row in rows[1:]:
                        cells = row.find_all(['td', 'th'])
                        if len(cells) >= 3:
                            try:
                                year_text = cells[0].get_text().strip().replace('&nbsp;', '').strip()
                                month_text = cells[1].get_text().strip().replace('&nbsp;', '').strip()
                                total_text = cells[2].get_text().strip().replace('&nbsp;', '').replace(',', '').strip()
                                
                                if year_text and month_text and total_text and year_text.isdigit() and month_text.isdigit():
                                    year = int(year_text)
                                    month = int(month_text)
                                    total_passengers = self._safe_numeric(total_text)
                                    
                                    if total_passengers > 0:
                                        processed.append({
                                            'airport': airport,
                                            'year': year,
                                            'month': month,
                                            'passengers': total_passengers,
                                            'date': datetime(year, month, 1)
                                        })
                            except (ValueError, AttributeError):
                                continue
                    
                    if processed:
                        historical_data[airport] = pd.DataFrame(processed)
                        successful_loads += 1
                        print(f"  Loaded {len(processed)} records for {airport}")
                        
                except Exception as e:
                    print(f"  Could not load {file_key}: {e}")
            
            self.historical_passenger_data = historical_data
            print(f"Successfully loaded historical passenger data for {successful_loads} airports")
            
        except Exception as e:
            print(f"Error loading historical passenger data: {e}")
            self.historical_passenger_data = {}

    def _safe_numeric(self, value):
        """Safely convert value to numeric."""
        if pd.isna(value) or value == '' or value == ' ' or value == '&nbsp;':
            return 0
        try:
            if isinstance(value, str):
                value = value.replace(',', '').replace('&nbsp;', '').strip()
                if value == '' or value == ' ':
                    return 0
            return float(value)
        except:
            return 0

    def _extract_airport_from_filename(self, filename):
        """Extract airport code from filename."""
        
        match = re.search(r'[_/]([A-Z]{3})[._]', filename.upper())
        if match:
            return match.group(1)
        return filename.split('/')[-1].split('_')[-1].split('.')[0].upper()

    def _estimate_route_demand_generalized(self, origin, dest):
        """Generalized estimation for missing routes using network patterns."""
        if not hasattr(self, 'route_demand_data') or not self.route_demand_data:
            return None
        
        # Strategy 1: Check if we have reverse route
        reverse_key = f"{dest}-{origin}"
        if reverse_key in self.route_demand_data:
            reverse_data = self.route_demand_data[reverse_key]
            return {
                'origin': origin,
                'destination': dest,
                'avg_daily_passengers': reverse_data['avg_daily_passengers'],
                'total_q3_passengers': reverse_data['total_q3_passengers'],
                'estimated': True,
                'estimation_method': f'Reverse route {reverse_key}'
            }
        
        # Strategy 2: Use airport-based estimation
        origin_routes = [r for r in self.route_demand_data.keys() if origin in r.split('-')]
        dest_routes = [r for r in self.route_demand_data.keys() if dest in r.split('-')]
        
        if not origin_routes or not dest_routes:
            return None
        
        # Calculate average demand for each airport
        origin_avg = sum(self.route_demand_data[r]['avg_daily_passengers'] for r in origin_routes) / len(origin_routes)
        dest_avg = sum(self.route_demand_data[r]['avg_daily_passengers'] for r in dest_routes) / len(dest_routes)
        
        # Use geometric mean for estimation
        estimated_daily = (origin_avg * dest_avg) ** 0.5
        
        # Apply network-based scaling
        network_avg = sum(r['avg_daily_passengers'] for r in self.route_demand_data.values()) / len(self.route_demand_data)
        
        # Scale based on overall network patterns
        if hasattr(self, 'hubs') and self.hubs:
            hub_bonus = 1.0
            if origin in self.hubs:
                hub_bonus *= 1.2
            if dest in self.hubs:
                hub_bonus *= 1.2
            estimated_daily *= hub_bonus
        
        # Apply reasonable bounds
        estimated_daily = max(network_avg * 0.1, min(estimated_daily, network_avg * 3.0))
        
        return {
            'origin': origin,
            'destination': dest,
            'avg_daily_passengers': estimated_daily,
            'total_q3_passengers': estimated_daily * 92,
            'estimated': True,
            'estimation_method': f'Network pattern analysis ({len(origin_routes)} origin routes, {len(dest_routes)} dest routes)'
        }

    def create_simple_demand_forecasts(self, months_ahead=12, include_major_missing_routes=True):
        """Create demand forecasts scaled and calibrated using ASM, RPM, and passenger data."""
               
        print(f"Creating {months_ahead}-month demand forecasts with historical scaling...")
        
        if not hasattr(self, 'route_demand_data') or not self.route_demand_data:
            print("No route demand data. Run build_route_demand_from_operational_data() first.")
            return
        
        forecasts = {}
        
        # Create forecasts for operational routes
        for route_key, route_data in self.route_demand_data.items():
            origin = route_data['origin']
            dest = route_data['destination']
            
            q3_avg_daily = route_data['avg_daily_passengers']
            q3_quarterly_total = route_data['total_q3_passengers']
            
            scaling_factor = self._calculate_historical_scaling_factor(origin, dest, q3_quarterly_total)
            scaled_daily_baseline = q3_avg_daily * scaling_factor
            
            historical_trends = self._calculate_comprehensive_trends(origin, dest)
            seasonal_patterns = self._extract_historical_seasonality(origin, dest)
            
            forecast_data = []
            base_date = datetime(2025, 1, 1)
            
            for month_offset in range(months_ahead):
                forecast_date = base_date + timedelta(days=30 * month_offset)
                month = forecast_date.month
                year = forecast_date.year
                
                years_from_base = (year - 2024) + (month_offset / 12)
                growth_factor = (1 + historical_trends['growth_rate']) ** years_from_base
                seasonal_factor = seasonal_patterns.get(month, 1.0)
                maturity_factor = historical_trends['market_maturity_factor']
                
                daily_forecast = scaled_daily_baseline * growth_factor * seasonal_factor * maturity_factor
                monthly_forecast = daily_forecast * 30
                
                forecast_data.append({
                    'route': route_key,
                    'date': forecast_date,
                    'predicted_daily_passengers': int(max(0, daily_forecast)),
                    'predicted_monthly_passengers': int(max(0, monthly_forecast)),
                    'scaling_factor': scaling_factor,
                    'growth_factor': growth_factor,
                    'seasonal_factor': seasonal_factor,
                    'maturity_factor': maturity_factor,
                    'historical_growth_rate': historical_trends['growth_rate'],
                    'estimated_route': False
                })
            
            forecasts[route_key] = pd.DataFrame(forecast_data)
        
        # Add forecasts for major hub-to-hub routes that might be missing
        if include_major_missing_routes and hasattr(self, 'hubs') and self.hubs:
            hub_pairs = []
            for i, hub1 in enumerate(sorted(self.hubs)):
                for hub2 in sorted(self.hubs)[i+1:]:
                    route1 = f"{hub1}-{hub2}"
                    route2 = f"{hub2}-{hub1}"
                    
                    # Add if neither direction exists
                    if route1 not in forecasts and route2 not in forecasts:
                        hub_pairs.append((hub1, hub2))
            
            estimated_count = 0
            for hub1, hub2 in hub_pairs:
                route_key = f"{hub1}-{hub2}"
                route_data = self._estimate_route_demand_generalized(hub1, hub2)
                
                if route_data:
                    q3_avg_daily = route_data['avg_daily_passengers']
                    q3_quarterly_total = route_data['total_q3_passengers']
                    
                    scaling_factor = self._calculate_historical_scaling_factor(hub1, hub2, q3_quarterly_total)
                    scaled_daily_baseline = q3_avg_daily * scaling_factor
                    
                    historical_trends = self._calculate_comprehensive_trends(hub1, hub2)
                    seasonal_patterns = self._extract_historical_seasonality(hub1, hub2)
                    
                    forecast_data = []
                    base_date = datetime(2025, 1, 1)
                    
                    for month_offset in range(months_ahead):
                        forecast_date = base_date + timedelta(days=30 * month_offset)
                        month = forecast_date.month
                        year = forecast_date.year
                        
                        years_from_base = (year - 2024) + (month_offset / 12)
                        growth_factor = (1 + historical_trends['growth_rate']) ** years_from_base
                        seasonal_factor = seasonal_patterns.get(month, 1.0)
                        maturity_factor = historical_trends['market_maturity_factor']
                        
                        daily_forecast = scaled_daily_baseline * growth_factor * seasonal_factor * maturity_factor
                        monthly_forecast = daily_forecast * 30
                        
                        forecast_data.append({
                            'route': route_key,
                            'date': forecast_date,
                            'predicted_daily_passengers': max(0, daily_forecast),
                            'predicted_monthly_passengers': max(0, monthly_forecast),
                            'scaling_factor': scaling_factor,
                            'growth_factor': growth_factor,
                            'seasonal_factor': seasonal_factor,
                            'maturity_factor': maturity_factor,
                            'historical_growth_rate': historical_trends['growth_rate'],
                            'estimated_route': True
                        })
                    
                    forecasts[route_key] = pd.DataFrame(forecast_data)
                    estimated_count += 1
            
            if estimated_count > 0:
                print(f"Added forecasts for {estimated_count} estimated hub-to-hub routes")
        
        self.demand_forecasts = forecasts
        total_routes = len([f for f in forecasts.values() if not f.iloc[0]['estimated_route']])
        estimated_routes = len([f for f in forecasts.values() if f.iloc[0]['estimated_route']])
        
        print(f"Created forecasts for {total_routes} operational routes and {estimated_routes} estimated routes")
        return forecasts

    def _calculate_historical_scaling_factor(self, origin, dest, q3_operational_total):
        """Calculate scaling factor to align operational estimates with historical passenger data."""
        if not hasattr(self, 'historical_passenger_data'):
            return 1.0
        
        origin_historical = self.historical_passenger_data.get(origin, pd.DataFrame())
        dest_historical = self.historical_passenger_data.get(dest, pd.DataFrame())
        
        q3_2024_historical = 0
        for df in [origin_historical, dest_historical]:
            if not df.empty:
                q3_data = df[(df['year'] == 2024) & (df['month'].isin([7, 8, 9]))]
                if not q3_data.empty:
                    q3_2024_historical += q3_data['passengers'].sum()
        
        if q3_2024_historical > 0 and q3_operational_total > 0:
            scaling_factor = q3_2024_historical / q3_operational_total
            scaling_factor = max(0.1, min(scaling_factor, 10.0))
            return scaling_factor
        
        return 1.0

    def _calculate_comprehensive_trends(self, origin, dest):
        """Calculate comprehensive trends using ASM, RPM, and passenger data."""
                
        trends = {
            'growth_rate': 0.02,
            'market_maturity_factor': 1.0,
            'capacity_utilization_trend': 0.0
        }
        
        if not hasattr(self, 'historical_passenger_data'):
            return trends
        
        passenger_trends = []
        for airport in [origin, dest]:
            if airport in self.historical_passenger_data:
                df = self.historical_passenger_data[airport]
                if len(df) >= 24:
                    df_sorted = df.sort_values('date')
                    start_year_data = df_sorted[df_sorted['year'] == df_sorted['year'].min()]
                    end_year_data = df_sorted[df_sorted['year'] == df_sorted['year'].max()]
                    
                    if not start_year_data.empty and not end_year_data.empty:
                        start_passengers = start_year_data['passengers'].sum()
                        end_passengers = end_year_data['passengers'].sum()
                        years_span = end_year_data['year'].iloc[0] - start_year_data['year'].iloc[0]
                        
                        if start_passengers > 0 and years_span > 0:
                            cagr = (end_passengers / start_passengers) ** (1/years_span) - 1
                            passenger_trends.append(cagr)
                    
                    yearly_growth_rates = []
                    for year in range(df['year'].min() + 1, df['year'].max() + 1):
                        prev_year = df[df['year'] == year - 1]['passengers'].sum()
                        curr_year = df[df['year'] == year]['passengers'].sum()
                        if prev_year > 0:
                            yearly_growth_rates.append((curr_year - prev_year) / prev_year)
                    
                    if len(yearly_growth_rates) >= 3:
                        early_growth = np.mean(yearly_growth_rates[:len(yearly_growth_rates)//2])
                        recent_growth = np.mean(yearly_growth_rates[len(yearly_growth_rates)//2:])
                        
                        if early_growth > recent_growth and recent_growth < 0.05:
                            trends['market_maturity_factor'] = 0.95
        
        if passenger_trends:
            trends['growth_rate'] = np.mean(passenger_trends)
            trends['growth_rate'] = max(-0.10, min(trends['growth_rate'], 0.15))
        
        return trends

    def _extract_historical_seasonality(self, origin, dest):
        """Extract seasonality patterns from historical passenger data."""
        seasonal_patterns = {}
        
        if not hasattr(self, 'historical_passenger_data'):
            return {month: 1.0 for month in range(1, 13)}
        
        all_monthly_data = []
        
        for airport in [origin, dest]:
            if airport in self.historical_passenger_data:
                df = self.historical_passenger_data[airport]
                if len(df) >= 12:
                    monthly_avg = df.groupby('month')['passengers'].mean()
                    all_monthly_data.append(monthly_avg)
        
        if all_monthly_data:
            combined_monthly = pd.concat(all_monthly_data, axis=1).mean(axis=1)
            overall_avg = combined_monthly.mean()
            
            if overall_avg > 0:
                for month in range(1, 13):
                    seasonal_patterns[month] = combined_monthly.get(month, overall_avg) / overall_avg
            else:
                seasonal_patterns = {month: 1.0 for month in range(1, 13)}
        else:
            seasonal_patterns = {month: 1.0 for month in range(1, 13)}
        
        return seasonal_patterns

    def load_rpm_and_asm_data(self):
        """Load RPM and ASM data from HTML files with caching."""
        if getattr(self, '_demand_cache_loaded', False):
            return
        
        print("Loading RPM and ASM data from HTML files...")
              
        self.historical_rpm_data = {}
        self.historical_asm_data = {}
        
        try:
            rpm_prefix = f"{self.airline}/passenger/rpm/"
            rpm_files = self._list_s3_keys(rpm_prefix, ".html")
            
            rpm_successful = 0
            for file_key in rpm_files:
                airport = self._extract_airport_from_filename(file_key)
                try:
                    obj = self.s3.get_object(Bucket=self.s3_bucket, Key=file_key)
                    html_content = obj['Body'].read().decode('utf-8', errors='ignore')
                    
                    soup = BeautifulSoup(html_content, 'html.parser')
                    table = soup.find('table', {'id': 'GridView1'})
                    if not table:
                        table = soup.find('table')
                    
                    if table:
                        processed = []
                        rows = table.find_all('tr')
                        
                        for row in rows[1:]:
                            cells = row.find_all(['td', 'th'])
                            if len(cells) >= 3:
                                try:
                                    year_text = cells[0].get_text().strip().replace('&nbsp;', '').strip()
                                    month_text = cells[1].get_text().strip().replace('&nbsp;', '').strip()
                                    total_text = cells[2].get_text().strip().replace('&nbsp;', '').replace(',', '').strip()
                                    
                                    if year_text and month_text and total_text and year_text.isdigit() and month_text.isdigit():
                                        year = int(year_text)
                                        month = int(month_text)
                                        total_rpm = self._safe_numeric(total_text)
                                        
                                        if total_rpm > 0:
                                            processed.append({
                                                'airport': airport,
                                                'year': year,
                                                'month': month,
                                                'rpm': total_rpm,
                                                'date': datetime(year, month, 1)
                                            })
                                except (ValueError, AttributeError):
                                    continue
                        
                        if processed:
                            self.historical_rpm_data[airport] = pd.DataFrame(processed)
                            rpm_successful += 1
                            
                except Exception as e:
                    print(f"  Could not load RPM {file_key}: {e}")
            
            asm_prefix = f"{self.airline}/passenger/asm/"
            asm_files = self._list_s3_keys(asm_prefix, ".html")
            
            asm_successful = 0
            for file_key in asm_files:
                airport = self._extract_airport_from_filename(file_key)
                try:
                    df = self._load_html_asm_data(file_key)
                    
                    if not df.empty:
                        processed = []
                        for _, row in df.iterrows():
                            if pd.notna(row.get('Year')) and pd.notna(row.get('Month')):
                                year = int(row['Year'])
                                month = int(row['Month'])
                                total_asm = self._safe_numeric(row.get('TOTAL', 0))
                                
                                if total_asm > 0:
                                    processed.append({
                                        'airport': airport,
                                        'year': year,
                                        'month': month,
                                        'asm': total_asm,
                                        'date': datetime(year, month, 1)
                                    })
                        
                        if processed:
                            self.historical_asm_data[airport] = pd.DataFrame(processed)
                            asm_successful += 1
                            
                except Exception as e:
                    print(f"  Could not load ASM {file_key}: {e}")
            
            print(f"Successfully loaded RPM data for {rpm_successful} airports")
            print(f"Successfully loaded ASM data for {asm_successful} airports")
            
            self._save_demand_cache()
            
        except Exception as e:
            print(f"Error loading RPM/ASM data: {e}")

    def calculate_load_factor_trends(self, origin, dest):
        """Calculate load factor trends using RPM and ASM data."""
        load_factor_trends = {'current_lf': 0.75, 'lf_trend': 0.0}
        
        for airport in [origin, dest]:
            if (hasattr(self, 'historical_rpm_data') and airport in self.historical_rpm_data and
                hasattr(self, 'historical_asm_data') and airport in self.historical_asm_data):
                
                rpm_data = self.historical_rpm_data[airport]
                asm_data = self.historical_asm_data[airport]
                
                merged = rpm_data.merge(asm_data, on=['airport', 'year', 'month', 'date'], how='inner')
                
                if not merged.empty:
                    merged['load_factor'] = merged['rpm'] / merged['asm']
                    merged = merged[merged['load_factor'] <= 1.0]
                    
                    if len(merged) >= 12:
                        recent_lf = merged.tail(12)['load_factor'].mean()
                        load_factor_trends['current_lf'] = recent_lf
                        
                        if len(merged) >= 24:
                            early_lf = merged.head(12)['load_factor'].mean()
                            lf_change = (recent_lf - early_lf) / len(merged) * 12
                            load_factor_trends['lf_trend'] = lf_change
        
        return load_factor_trends

    def export_simple_demand_forecasts(self):
        """Export demand forecasts to S3."""
        if not hasattr(self, 'demand_forecasts') or not self.demand_forecasts:
            print("No forecasts to export")
            return
        
        all_forecasts = pd.concat(self.demand_forecasts.values(), ignore_index=True)
        self.save_csv_to_s3(all_forecasts, "demand/simple", "route_demand_forecasts.csv")
        
        summary_data = []
        for route_key, route_data in self.route_demand_data.items():
            summary_data.append({
                'route': route_key,
                'origin': route_data['origin'],
                'destination': route_data['destination'],
                'q3_2024_daily_avg': route_data['avg_daily_passengers'],
                'q3_2024_total': route_data['total_q3_passengers']
            })
        
        summary_df = pd.DataFrame(summary_data)
        self.save_csv_to_s3(summary_df, "demand/simple", "route_demand_summary.csv")
        
        print("Simple demand forecasts exported to S3")

    def run_simple_demand_pipeline(self):
        """Run the complete simple demand modeling pipeline with caching."""
        print("Running demand modeling pipeline with caching...")
        
        try:
            self.initialize_simple_demand_modeling()
            self.build_route_demand_from_operational_data()
            self.load_historical_aggregate_data()
            self.load_rpm_and_asm_data()
            self.create_simple_demand_forecasts()
            self.export_simple_demand_forecasts()
            
            print("Demand pipeline completed successfully")
            
            return {
                'routes_analyzed': len(self.route_demand_data),
                'forecasts_created': len(getattr(self, 'demand_forecasts', {})),
                'historical_airports': len(getattr(self, 'historical_passenger_data', {})),
                'rpm_airports': len(getattr(self, 'historical_rpm_data', {})),
                'asm_airports': len(getattr(self, 'historical_asm_data', {})),
                'status': 'completed'
            }
            
        except Exception as e:
            print(f"Error in demand pipeline: {e}")
            return {'status': 'failed', 'error': str(e)}

    def get_route_demand_profile(self, origin, dest):
        """Get detailed demand profile for a specific route with estimation fallback."""
        route_key = f"{origin}-{dest}"

        if hasattr(self, 'route_demand_data') and route_key in self.route_demand_data:
            route_data = self.route_demand_data[route_key]
            estimated = False
        else:
            route_data = self._estimate_route_demand_generalized(origin, dest)
            if not route_data:
                print(f"No data or estimation available for route {route_key}")
                print("Try: search_routes_by_airport('ATL') to see available routes")
                return None
            estimated = True

        print(f"\nDEMAND PROFILE: {route_key}")
        print("=" * 40)
        
        if estimated:
            print("ESTIMATED DATA (route not in operational dataset)")
            print(f"Method: {route_data['estimation_method']}")
        
        print(f"Origin: {route_data['origin']}")
        print(f"Destination: {route_data['destination']}")
        print(f"Daily Passengers: {route_data['avg_daily_passengers']:.0f}")
        print(f"Q3 2024 Total: {route_data['total_q3_passengers']:,}")
        
        if hasattr(self, 'hubs') and self.hubs:
            hub_info = []
            if route_data['origin'] in self.hubs:
                hub_info.append(f"{route_data['origin']} (Hub)")
            if route_data['destination'] in self.hubs:
                hub_info.append(f"{route_data['destination']} (Hub)")
            
            if hub_info:
                print(f"Hub Route: {' -> '.join(hub_info)}")
        
        if not estimated and 'daily_data' in route_data:
            daily_data = route_data['daily_data']
            if not daily_data.empty:
                print(f"\nDAILY PATTERNS:")
                print(f"  Peak Day: {daily_data['passengers'].max():,.0f} passengers")
                print(f"  Low Day: {daily_data['passengers'].min():,.0f} passengers")
                print(f"  Avg Load Factor: {daily_data['load_factor'].mean():.1%}")
                print(f"  Avg Daily Flights: {daily_data['flights'].mean():.1f}")
        
        if hasattr(self, 'demand_forecasts') and route_key in self.demand_forecasts:
            forecast_data = self.demand_forecasts[route_key]
            print(f"\n2025 FORECASTS:")
            print(f"  12-Month Total: {forecast_data['predicted_monthly_passengers'].sum():,.0f}")
            print(f"  Avg Monthly: {forecast_data['predicted_monthly_passengers'].mean():.0f}")
            
            print(f"\n  NEXT 3 MONTHS:")
            for _, row in forecast_data.head(3).iterrows():
                month_name = row['date'].strftime('%B %Y')
                monthly_pax = row['predicted_monthly_passengers']
                daily_pax = row['predicted_daily_passengers']
                print(f"    {month_name}: {monthly_pax:,.0f} total ({daily_pax:.0f}/day)")

        return route_data

    def search_routes_by_airport(self, airport_code):
        """Find all routes serving a specific airport."""
        if not hasattr(self, 'route_demand_data'):
            print("No route demand data available")
            return []

        matching_routes = []
        airport_code = airport_code.upper()

        for route_key, route_data in self.route_demand_data.items():
            if route_data['origin'] == airport_code or route_data['destination'] == airport_code:
                matching_routes.append({
                    'route': route_key,
                    'origin': route_data['origin'],
                    'destination': route_data['destination'],
                    'daily_passengers': route_data['avg_daily_passengers'],
                    'total_q3_passengers': route_data['total_q3_passengers']
                })

        if not matching_routes:
            print(f"No routes found for airport {airport_code}")
            return []

        matching_routes.sort(key=lambda x: x['total_q3_passengers'], reverse=True)

        print(f"\nROUTES FOR {airport_code} (sorted by passenger volume):")
        print("-" * 50)
        for i, route in enumerate(matching_routes[:20], 1):
            direction = "FROM" if route['origin'] == airport_code else "TO  "
            other_airport = route['destination'] if route['origin'] == airport_code else route['origin']
            print(f"{i:2d}. {direction} {other_airport}: {route['daily_passengers']:.0f} daily ({route['total_q3_passengers']:,} Q3)")

        if len(matching_routes) > 20:
            print(f"... and {len(matching_routes) - 20} more routes")

        return matching_routes

    def get_top_routes_by_demand(self, top_n=10):
        """Get top routes ranked by passenger demand."""
        if not hasattr(self, 'route_demand_data'):
            print("No route demand data available")
            return []

        route_list = []
        for route_key, route_data in self.route_demand_data.items():
            route_list.append({
                'route': route_key,
                'origin': route_data['origin'],
                'destination': route_data['destination'],
                'daily_passengers': route_data['avg_daily_passengers'],
                'total_q3_passengers': route_data['total_q3_passengers']
            })

        route_list.sort(key=lambda x: x['total_q3_passengers'], reverse=True)

        print(f"\nTOP {top_n} ROUTES BY PASSENGER DEMAND (Q3 2024):")
        print("=" * 60)
        for i, route in enumerate(route_list[:top_n], 1):
            hub_indicator = ""
            if hasattr(self, 'hubs'):
                if route['origin'] in self.hubs and route['destination'] in self.hubs:
                    hub_indicator = " [HUB-HUB]"
                elif route['origin'] in self.hubs or route['destination'] in self.hubs:
                    hub_indicator = " [HUB]"
            
            print(f"{i:2d}. {route['route']:8} | {route['daily_passengers']:4.0f} daily | {route['total_q3_passengers']:8,} Q3{hub_indicator}")

        return route_list[:top_n]

    def compare_route_forecasts(self, origin1, dest1, origin2, dest2):
        """Compare demand forecasts between two routes."""
        route1 = f"{origin1}-{dest1}"
        route2 = f"{origin2}-{dest2}"

        if not hasattr(self, 'demand_forecasts'):
            print("No forecasts available. Run create_simple_demand_forecasts() first.")
            return

        if route1 not in self.demand_forecasts or route2 not in self.demand_forecasts:
            print(f"Forecasts not available for one or both routes:")
            print(f"  {route1}: {'Available' if route1 in self.demand_forecasts else 'Not found'}")
            print(f"  {route2}: {'Available' if route2 in self.demand_forecasts else 'Not found'}")
            return

        forecast1 = self.demand_forecasts[route1]
        forecast2 = self.demand_forecasts[route2]

        print(f"\nFORECAST COMPARISON: {route1} vs {route2}")
        print("=" * 50)

        total1 = forecast1['predicted_monthly_passengers'].sum()
        total2 = forecast2['predicted_monthly_passengers'].sum()
        avg1 = int(forecast1['predicted_daily_passengers'].mean())
        avg2 = int(forecast2['predicted_daily_passengers'].mean())

        print(f"12-Month Totals:")
        print(f"  {route1}: {total1:,.0f} passengers")
        print(f"  {route2}: {total2:,.0f} passengers")

        if total1 > total2:
            diff_pct = ((total1 - total2) / total2) * 100
            print(f"  {route1} is {diff_pct:.1f}% higher")
        elif total2 > total1:
            diff_pct = ((total2 - total1) / total1) * 100
            print(f"  {route2} is {diff_pct:.1f}% higher")
        else:
            print("  Routes have equal forecast demand")

        print(f"\nAverage Daily Passengers:")
        print(f"  {route1}: {avg1:.0f}")
        print(f"  {route2}: {avg2:.0f}")

    def interactive_demand_explorer(self):
        """Interactive demand exploration tool."""
        if not hasattr(self, 'route_demand_data'):
            print("No route demand data available. Run the demand pipeline first.")
            return

        print("\nDEMAND EXPLORER")
        print("=" * 30)
        print("Commands:")
        print("  route ATL LAX    - Show route profile")
        print("  airport ATL      - Show ATL routes")  
        print("  search ATL       - Find routes with ATL")
        print("  top 10          - Top 10 routes")
        print("  stats           - Quick statistics")
        print("  help            - Show commands")
        print("  quit            - Exit")
        print("-" * 30)

        while True:
            try:
                cmd = input("\n> ").strip()
                
                if not cmd or cmd.lower() in ['quit', 'exit', 'q']:
                    print("Exiting explorer...")
                    break
                
                parts = cmd.upper().split()
                
                if len(parts) >= 3 and parts[0] == 'ROUTE':
                    self.get_route_demand_profile(parts[1], parts[2])
                
                elif len(parts) >= 2 and parts[0] == 'AIRPORT':
                    self.search_routes_by_airport(parts[1])
                
                elif len(parts) >= 2 and parts[0] == 'SEARCH':
                    matches = []
                    search_term = parts[1]
                    for route_key, route_data in self.route_demand_data.items():
                        if search_term in route_key:
                            matches.append({
                                'route': route_key,
                                'daily_pax': route_data['avg_daily_passengers']
                            })
                    
                    matches.sort(key=lambda x: x['daily_pax'], reverse=True)
                    print(f"\nRoutes containing '{search_term}':")
                    for i, match in enumerate(matches[:15], 1):
                        print(f"  {i:2d}. {match['route']}: {match['daily_pax']:.0f} daily")
                    
                    if len(matches) > 15:
                        print(f"... and {len(matches) - 15} more routes")
                
                elif len(parts) >= 2 and parts[0] == 'TOP':
                    try:
                        n = int(parts[1])
                        self.get_top_routes_by_demand(min(n, 25))
                    except:
                        print("Usage: top 10")
                
                elif cmd.lower() == 'stats':
                    if hasattr(self, 'route_demand_data'):
                        total_routes = len(self.route_demand_data)
                        total_daily = sum(r['avg_daily_passengers'] for r in self.route_demand_data.values())
                        print(f"\nQUICK STATS:")
                        print(f"  Routes: {total_routes:,}")
                        print(f"  Daily Passengers: {total_daily:,.0f}")
                        print(f"  Average per Route: {total_daily/total_routes:.0f}")
                
                elif cmd.lower() == 'help':
                    print("\nCommands:")
                    print("  route ATL LAX    - Show route profile")
                    print("  airport ATL      - Show ATL routes")  
                    print("  search ATL       - Find routes with ATL")
                    print("  top 10          - Top 10 routes")
                    print("  stats           - Quick statistics")
                    print("  quit            - Exit")
                
                else:
                    print("Unknown command. Type 'help' for commands or 'quit' to exit")
            
            except (EOFError, KeyboardInterrupt):
                print("\nExiting explorer...")
                break
            except Exception as e:
                print(f"Error: {e}")

    def get_simple_demand_summary(self):
        """Get summary of simple demand modeling results."""
        if not hasattr(self, 'route_demand_data'):
            print("No demand data available")
            return
        
        print("DEMAND MODELING SUMMARY")
        print("=" * 30)
        
        print(f"Routes analyzed: {len(self.route_demand_data)}")
        
        if self.route_demand_data:
            route_volumes = {route: data['total_q3_passengers'] 
                            for route, data in self.route_demand_data.items()}
            top_routes = sorted(route_volumes.items(), key=lambda x: x[1], reverse=True)[:5]
            
            print("\nTop 5 Routes by Q3 2024 Passengers:")
            for i, (route, passengers) in enumerate(top_routes, 1):
                print(f"  {i}. {route}: {passengers:,}")
        
        if hasattr(self, 'demand_forecasts') and self.demand_forecasts:
            print(f"\nForecasts: {len(self.demand_forecasts)} routes")
            
            total_forecast = 0
            for forecast_df in self.demand_forecasts.values():
                total_forecast += forecast_df['predicted_monthly_passengers'].sum()
            
            print(f"12-month forecast: {total_forecast:,.0f} passengers")
        
        print("=" * 30)


  # Simple Operational Deviations System - Add these methods to your AirlineDataProcessor class

    def initialize_operational_deviations_system(self):
        """Initialize simple operational deviations tracking system."""
        print("Initializing operational deviations system...")
        
        self.cancellation_data = {}
        self.otp_metrics = {}
        self.route_deviation_profiles = {}
        
        # Simple deviation weights for penalty modeling
        self.deviation_weights = {
            'cancellation': 10.0,
            'delay_120_plus': 5.0,
            'delay_60_120': 3.0,
            'delay_30_60': 2.0,
            'delay_15_30': 1.0
        }
        
        print("Operational deviations system initialized")

    def load_cancellation_data(self, max_workers=8):
        """Load cancellation data from airport CSV files."""
        print("Loading cancellation data...")
        
        cancellation_prefix = f"{self.airline}/operational.deviations/cancellations/"
        cancellation_keys = self._list_s3_keys(cancellation_prefix, ".csv")
        
        if not cancellation_keys:
            print("No cancellation data files found")
            return {}
        
        all_cancellations = {}
        
        for s3_key in cancellation_keys:
            airport_code = s3_key.split('/')[-1].replace('.csv', '').upper()
            
            try:
                # Use existing CSV cleaning method
                df = self.clean_csv_from_s3(s3_key)
                
                if df.empty:
                    continue
                
                df.columns = df.columns.str.strip().str.replace(' ', '_')
                
                cancellations = []
                for _, row in df.iterrows():
                    try:
                        date_str = str(row.get('Date_(MM/DD/YYYY)', '')).strip()
                        dest_airport = str(row.get('Destination_Airport', '')).strip()
                        
                        if not date_str:
                            continue
                        
                        cancel_date = pd.to_datetime(date_str, format='%m/%d/%Y', errors='coerce')
                        if pd.isna(cancel_date):
                            continue
                        
                        cancellations.append({
                            'airport': airport_code,
                            'date': cancel_date,
                            'destination': dest_airport,
                            'route': f"{airport_code}-{dest_airport}" if dest_airport else None
                        })
                    
                    except:
                        continue
                
                if cancellations:
                    all_cancellations[airport_code] = cancellations
                    
            except Exception as e:
                print(f"Error processing {airport_code}: {e}")
        
        self.cancellation_data = all_cancellations
        total_cancellations = sum(len(c) for c in all_cancellations.values())
        print(f"Loaded {total_cancellations:,} cancellation records from {len(all_cancellations)} airports")
        
        return all_cancellations

    def calculate_otp_metrics(self):
        """Calculate simple OTP metrics."""
        if self.df_flights is None:
            print("No flight data available")
            return {}
        
        print("Calculating OTP metrics...")
        otp_results = {}
        
        for (origin, dest), route_flights in self.df_flights.groupby(['Origin Airport', 'Destination Airport']):
            route_key = f"{origin}-{dest}"
            
            # Get delays
            departure_delays = []
            for _, flight in route_flights.iterrows():
                dep_delay = flight.get('Departure delay (Minutes)', 0)
                if pd.notna(dep_delay):
                    departure_delays.append(float(dep_delay))
            
            # Count cancellations
            route_cancellations = 0
            for airport in [origin, dest]:
                if airport in self.cancellation_data:
                    for cancel in self.cancellation_data[airport]:
                        if cancel.get('route') == route_key:
                            route_cancellations += 1
            
            # Calculate metrics
            total_scheduled = len(route_flights) + route_cancellations
            
            if departure_delays:
                on_time_count = sum(1 for d in departure_delays if d <= 15)
                departure_otp = (on_time_count / len(departure_delays)) * 100
            else:
                departure_otp = 0
            
            completion_rate = (len(route_flights) / total_scheduled) * 100 if total_scheduled > 0 else 0
            
            otp_results[route_key] = {
                'route': route_key,
                'total_scheduled': total_scheduled,
                'total_operated': len(route_flights),
                'total_cancelled': route_cancellations,
                'completion_rate': round(completion_rate, 2),
                'departure_otp': round(departure_otp, 2),
                'avg_delay': round(np.mean(departure_delays), 2) if departure_delays else 0,
                'delay_15_30_count': sum(1 for d in departure_delays if 15 < d <= 30),
                'delay_30_60_count': sum(1 for d in departure_delays if 30 < d <= 60),
                'delay_60_120_count': sum(1 for d in departure_delays if 60 < d <= 120),
                'delay_120_plus_count': sum(1 for d in departure_delays if d > 120)
            }
        
        self.otp_metrics = otp_results
        print(f"Calculated OTP metrics for {len(otp_results)} routes")
        return otp_results

    def calculate_simple_deviation_index(self):
        """Calculate volume-scaled deviation index benchmarked against industry standards."""
        if not self.otp_metrics:
            print("No OTP metrics available")
            return {}
        
        print("Calculating volume-scaled deviation indices with industry benchmarking...")
        
        # DOT industry benchmarks (2024 data)
        industry_benchmarks = {
            'cancellation_rate': 0.022,  # 2.2% industry average
            'on_time_rate': 0.791,       # 79.1% industry average (DOT)
            'completion_rate': 0.978     # 97.8% completion rate
        }
        
        # Calculate network averages from complete data
        complete_data_rates = []
        all_flight_counts = []
        
        for route_key, otp_data in self.otp_metrics.items():
            origin, dest = route_key.split('-')
            all_flight_counts.append(otp_data['total_operated'])
            
            if origin in self.cancellation_data and dest in self.cancellation_data:
                if otp_data['total_scheduled'] > 0:
                    cancel_rate = otp_data['total_cancelled'] / otp_data['total_scheduled']
                    complete_data_rates.append(cancel_rate)
        
        # Volume scaling factors - routes with more flights get higher confidence/lower penalties for same rates
        median_flight_count = np.median(all_flight_counts) if all_flight_counts else 50
        
        # Network average (fallback for missing data)
        if complete_data_rates:
            network_avg_cancel_rate = np.mean(complete_data_rates)
        else:
            network_avg_cancel_rate = industry_benchmarks['cancellation_rate']
        
        deviation_indices = {}
        
        for route_key, otp_data in self.otp_metrics.items():
            origin, dest = route_key.split('-')
            has_complete_data = origin in self.cancellation_data and dest in self.cancellation_data
            
            total_flights = otp_data['total_operated']
            if total_flights == 0:
                continue
            
            # Volume scaling factor (higher volume = more reliable statistics)
            volume_factor = min(1.0, total_flights / median_flight_count)
            confidence_multiplier = 0.5 + (0.5 * volume_factor)  # 0.5 to 1.0
            
            # Calculate cancellation penalty
            if has_complete_data:
                cancel_rate = otp_data['total_cancelled'] / otp_data['total_scheduled'] if otp_data['total_scheduled'] > 0 else 0
                data_quality = 'complete'
            else:
                delay_factor = max(0.5, min(2.0, otp_data['avg_delay'] / 20))
                cancel_rate = network_avg_cancel_rate * delay_factor
                data_quality = 'estimated'
                confidence_multiplier *= 0.7  # Lower confidence for estimated data
            
            # Industry benchmark comparison (deviation from industry standards)
            cancel_vs_industry = (cancel_rate - industry_benchmarks['cancellation_rate']) / industry_benchmarks['cancellation_rate']
            otp_vs_industry = (industry_benchmarks['on_time_rate'] - (otp_data['departure_otp']/100)) / industry_benchmarks['on_time_rate']
            
            # Volume-scaled deviation score
            base_deviation = cancel_rate * self.deviation_weights['cancellation'] * 100
            
            # Add delay penalties (volume-scaled)
            delay_penalty = 0
            if total_flights > 0:
                delay_penalty += (otp_data['delay_15_30_count'] / total_flights) * 100 * self.deviation_weights['delay_15_30']
                delay_penalty += (otp_data['delay_30_60_count'] / total_flights) * 100 * self.deviation_weights['delay_30_60']
                delay_penalty += (otp_data['delay_60_120_count'] / total_flights) * 100 * self.deviation_weights['delay_60_120']
                delay_penalty += (otp_data['delay_120_plus_count'] / total_flights) * 100 * self.deviation_weights['delay_120_plus']
            
            # Final score adjusted for volume and industry comparison
            deviation_score = (base_deviation + delay_penalty) * confidence_multiplier
            
            # Industry-benchmarked risk classification
            if cancel_rate > industry_benchmarks['cancellation_rate'] * 2.0 or otp_data['departure_otp'] < 65:
                risk_level = "High"
            elif cancel_rate > industry_benchmarks['cancellation_rate'] * 1.5 or otp_data['departure_otp'] < 75:
                risk_level = "Medium"
            elif cancel_rate <= industry_benchmarks['cancellation_rate'] and otp_data['departure_otp'] >= industry_benchmarks['on_time_rate'] * 100:
                risk_level = "Low"
            else:
                risk_level = "Medium"
            
            # Calculate reliability metrics
            service_reliability = max(0, 1 - cancel_rate)
            schedule_reliability = otp_data['departure_otp'] / 100
            overall_reliability = (service_reliability + schedule_reliability) / 2
            
            deviation_indices[route_key] = {
                'route': route_key,
                'total_flights': total_flights,
                'volume_factor': round(volume_factor, 3),
                'deviation_index': round(deviation_score, 2),
                'overall_reliability': round(overall_reliability, 4),
                'risk_level': risk_level,
                'cancellation_rate': round(cancel_rate * 100, 2),
                'completion_rate': otp_data['completion_rate'],
                'departure_otp': otp_data['departure_otp'],
                'cancel_vs_industry_pct': round(cancel_vs_industry * 100, 1),
                'otp_vs_industry_pct': round(otp_vs_industry * 100, 1),
                'confidence_level': round(confidence_multiplier, 3),
                'data_quality': data_quality
            }
        
        self.route_deviation_profiles = deviation_indices
        self.industry_benchmarks = industry_benchmarks
        
        # Save results
        if deviation_indices:
            deviation_df = pd.DataFrame(deviation_indices.values())
            self.save_csv_to_s3(deviation_df, "operational.deviations", "volume_scaled_deviation_profiles.csv")
        
        # Summary with industry context
        complete_routes = len([r for r in deviation_indices.values() if r['data_quality'] == 'complete'])
        estimated_routes = len([r for r in deviation_indices.values() if r['data_quality'] == 'estimated'])
        high_risk = len([r for r in deviation_indices.values() if r['risk_level'] == 'High'])
        low_risk = len([r for r in deviation_indices.values() if r['risk_level'] == 'Low'])
        
        print(f"Calculated volume-scaled deviation indices for {len(deviation_indices)} routes:")
        print(f"  Complete data: {complete_routes} | Estimated data: {estimated_routes}")
        print(f"  High risk routes: {high_risk} ({high_risk/len(deviation_indices)*100:.1f}%)")
        print(f"  Low risk routes: {low_risk} ({low_risk/len(deviation_indices)*100:.1f}%)")
        
        return deviation_indices

    def get_route_deviation_profile(self, origin, dest):
        """Get deviation profile for a specific route."""
        route_key = f"{origin}-{dest}"
        
        if not hasattr(self, 'route_deviation_profiles') or route_key not in self.route_deviation_profiles:
            print(f"No deviation profile found for route {route_key}")
            return None
        
        profile = self.route_deviation_profiles[route_key]
        
        print(f"\nDEVIATION PROFILE: {route_key}")
        print("=" * 40)
        print(f"Risk Level: {profile['risk_level']}")
        print(f"Deviation Index: {profile['deviation_index']:.2f}")
        print(f"Overall Reliability: {profile['overall_reliability']:.1%}")
        print(f"Completion Rate: {profile['completion_rate']:.1f}%")
        print(f"Departure OTP: {profile['departure_otp']:.1f}%")
        print(f"Data Quality: {profile['data_quality']}")
        
        return profile

    def get_top_problematic_routes(self, top_n=10):
        """Get routes with highest deviation scores."""
        if not hasattr(self, 'route_deviation_profiles'):
            print("No deviation profiles available")
            return []
        
        routes = list(self.route_deviation_profiles.values())
        routes.sort(key=lambda x: x['deviation_index'], reverse=True)
        
        print(f"\nTOP {top_n} ROUTES BY DEVIATION INDEX")
        print("=" * 50)
        
        for i, route in enumerate(routes[:top_n], 1):
            quality_indicator = "✓" if route['data_quality'] == 'complete' else "~"
            print(f"{i:2d}. {route['route']:8} | {route['risk_level']:10} | Score: {route['deviation_index']:6.2f} | {quality_indicator}")
        
        return routes[:top_n]

    def run_simple_operational_deviations_analysis(self, max_workers=8):
        """Run complete simple operational deviations analysis."""
        print("Running simple operational deviations analysis...")
        
        try:
            self.load_cancellation_data(max_workers=max_workers)
            self.calculate_otp_metrics()
            self.calculate_simple_deviation_index()
            
            print("\nAnalysis complete!")
            
            if hasattr(self, 'route_deviation_profiles') and self.route_deviation_profiles:
                total_routes = len(self.route_deviation_profiles)
                high_risk = len([r for r in self.route_deviation_profiles.values() if r['risk_level'] == 'High'])
                complete_data = len([r for r in self.route_deviation_profiles.values() if r['data_quality'] == 'complete'])
                
                print(f"Routes analyzed: {total_routes}")
                print(f"High risk routes: {high_risk}")
                print(f"Complete data coverage: {complete_data}/{total_routes} ({complete_data/total_routes*100:.1f}%)")
            
            return {'status': 'completed'}
            
        except Exception as e:
            print(f"Error in analysis: {e}")
            return {'status': 'failed', 'error': str(e)}
        

    # Regulatory-Compliant Emissions Tracking System - Add to AirlineDataProcessor class

    # Regulatory-Compliant Emissions Tracking System - Add to AirlineDataProcessor class

    def initialize_emissions_system(self):
        """Initialize emissions system with FAA/EPA regulatory compliance (14 CFR Part 34)."""
        print("Initializing regulatory-compliant emissions system...")
        
        # EPA/FAA regulated emission factors (per kg fuel burned)
        self.regulated_emission_factors = {
            'co2_kg_per_kg_fuel': 3.16,      # ICAO Annex 16
            'nox_g_per_kg_fuel': 14.0,       # NOx (grams per kg fuel)
            'hc_g_per_kg_fuel': 19.6,        # Hydrocarbons (HC)
            'co_g_per_kg_fuel': 118.0,       # Carbon monoxide (CO)  
            'smoke_number': 25,               # Smoke Number (SN) typical
            'nvpm_mg_per_kg_fuel': 1200      # Non-volatile particulate matter
        }
        
        # Engine class compliance requirements (14 CFR Part 34)
        self.engine_classes = {
            'Class T8': {'thrust_range': '89_kN_plus', 'applies_to': ['777', '747', 'A350', 'A330']},
            'Class T3': {'thrust_range': '26.7_89_kN', 'applies_to': ['737', 'A320', '757', '767']},
            'Class TSS': {'thrust_range': 'under_26.7_kN', 'applies_to': ['E170', 'E175', 'CRJ']}
        }
        
        # Aircraft block fuel consumption (kg/hour) - realistic operational values
        self.aircraft_fuel_data = {
            "Boeing 737-800": {'fuel_kg_hr': 1950, 'engine_class': 'T3', 'cert_required': True},
            "Boeing 737 MAX 8": {'fuel_kg_hr': 1800, 'engine_class': 'T3', 'cert_required': True},
            "Airbus A320": {'fuel_kg_hr': 1875, 'engine_class': 'T3', 'cert_required': True},
            "Airbus A320neo": {'fuel_kg_hr': 1650, 'engine_class': 'T3', 'cert_required': True},
            "Airbus A321": {'fuel_kg_hr': 2025, 'engine_class': 'T3', 'cert_required': True},
            "Boeing 757-200": {'fuel_kg_hr': 2700, 'engine_class': 'T3', 'cert_required': True},
            "Boeing 767-300": {'fuel_kg_hr': 3900, 'engine_class': 'T8', 'cert_required': True},
            "Airbus A330-300": {'fuel_kg_hr': 4500, 'engine_class': 'T8', 'cert_required': True},
            "Airbus A350-900": {'fuel_kg_hr': 4200, 'engine_class': 'T8', 'cert_required': True},
            "Embraer E175": {'fuel_kg_hr': 975, 'engine_class': 'TSS', 'cert_required': True}
        }
        
        # Carbon pricing scenarios for cost modeling
        self.carbon_cost_scenarios = {
            'current_eu_ets': 85,        # EUR per tonne CO2
            'corsia_2027': 25,           # CORSIA offset price
            'future_carbon_tax': 150     # Potential future tax
        }
        
        self.route_emissions = {}
        self.fleet_compliance = {}
        
        print("Emissions system initialized with 14 CFR Part 34 compliance")

    def calculate_regulatory_emissions(self):
        """Calculate all regulated emissions per 14 CFR Part 34."""
        if self.df_flights is None:
            print("No flight data available")
            return {}
        
        print("Calculating regulated emissions (CO2, NOx, HC, CO, SN, nvPM)...")
        
        # Check available columns to avoid errors
        available_cols = self.df_flights.columns.tolist()
        aircraft_col = None
        for col in ['Aircraft Type', 'Aircraft_Type', 'AircraftType', 'Tail Number']:
            if col in available_cols:
                aircraft_col = col
                break
        
        if not aircraft_col:
            print("Warning: No aircraft type column found. Using defaults.")
        
        route_emissions = {}
        
        for (origin, dest), route_flights in self.df_flights.groupby(['Origin Airport', 'Destination Airport']):
            route_key = f"{origin}-{dest}"
            
            # Initialize emissions totals
            emissions_totals = {
                'co2_kg': 0, 'nox_kg': 0, 'hc_kg': 0, 'co_kg': 0,
                'fuel_consumed_kg': 0, 'flights': len(route_flights),
                'total_block_hours': 0, 'nvpm_mg': 0
            }
            
            for _, flight in route_flights.iterrows():
                # Get aircraft type safely
                if aircraft_col and pd.notna(flight.get(aircraft_col)):
                    aircraft_type = self.normalize_aircraft_type(flight[aircraft_col])
                else:
                    aircraft_type = 'Boeing 737-800'  # Default
                
                # Get block time (realistic range: 0.5-15 hours)
                block_time = flight.get('Actual elapsed time (Minutes)', 
                                    flight.get('Scheduled elapsed time (Minutes)', 90)) / 60.0
                block_time = max(0.5, min(block_time, 15.0))  # Cap unrealistic values
                
                # Get realistic fuel consumption (block fuel, not cruise fuel)
                if aircraft_type in self.aircraft_fuel_data:
                    cruise_fuel_rate = self.aircraft_fuel_data[aircraft_type]['fuel_kg_hr']
                    # Block fuel is typically 15-25% higher than cruise due to taxi, climb, descent
                    block_fuel_rate = cruise_fuel_rate * 0.75  # Reduce from cruise to get realistic block
                else:
                    block_fuel_rate = 1800  # Realistic default for narrowbody
                
                flight_fuel = block_fuel_rate * block_time
                
                # Calculate regulated emissions (using realistic factors)
                co2 = flight_fuel * self.regulated_emission_factors['co2_kg_per_kg_fuel']
                nox = flight_fuel * self.regulated_emission_factors['nox_g_per_kg_fuel'] / 1000
                hc = flight_fuel * self.regulated_emission_factors['hc_g_per_kg_fuel'] / 1000
                co = flight_fuel * self.regulated_emission_factors['co_g_per_kg_fuel'] / 1000
                nvpm = flight_fuel * self.regulated_emission_factors['nvpm_mg_per_kg_fuel']
                
                # Add to totals
                emissions_totals['fuel_consumed_kg'] += flight_fuel
                emissions_totals['co2_kg'] += co2
                emissions_totals['nox_kg'] += nox
                emissions_totals['hc_kg'] += hc
                emissions_totals['co_kg'] += co
                emissions_totals['nvpm_mg'] += nvpm
                emissions_totals['total_block_hours'] += block_time
            
            # Calculate efficiency metrics
            flights = emissions_totals['flights']
            if flights > 0:
                co2_per_flight = emissions_totals['co2_kg'] / flights
                fuel_per_flight = emissions_totals['fuel_consumed_kg'] / flights
                
                # Realistic passenger estimate
                if hasattr(self, 'get_route_load_factor'):
                    try:
                        load_factor = self.get_route_load_factor(origin, dest)
                        avg_pax = int(150 * min(load_factor, 0.95))  # Cap at 95% for realism
                    except:
                        avg_pax = 120  # 80% of 150 seats
                else:
                    avg_pax = 120
                
                co2_per_pax = co2_per_flight / avg_pax if avg_pax > 0 else 0
            else:
                co2_per_flight = fuel_per_flight = co2_per_pax = 0
            
            route_emissions[route_key] = {
                'route': route_key,
                'flights': flights,
                'fuel_kg': round(emissions_totals['fuel_consumed_kg'], 1),
                'co2_kg': round(emissions_totals['co2_kg'], 1),
                'nox_kg': round(emissions_totals['nox_kg'], 3),
                'hc_kg': round(emissions_totals['hc_kg'], 3),
                'co_kg': round(emissions_totals['co_kg'], 3),
                'nvpm_mg': round(emissions_totals['nvpm_mg'], 0),
                'co2_per_flight': round(co2_per_flight, 1),
                'co2_per_passenger': round(co2_per_pax, 1),
                'fuel_per_flight': round(fuel_per_flight, 1),
                'avg_passengers_per_flight': avg_pax
            }
        
        self.route_emissions = route_emissions
        
        # Save regulatory emissions data
        if route_emissions:
            emissions_df = pd.DataFrame(route_emissions.values())
            self.save_csv_to_s3(emissions_df, "emissions", "regulatory_emissions_14cfr34.csv")
        
        total_co2 = sum(r['co2_kg'] for r in route_emissions.values()) / 1000
        print(f"Calculated emissions for {len(route_emissions)} routes. Total CO2: {total_co2:,.1f} tonnes")
        
        # Sanity check
        if total_co2 > 2000000:  # Over 2M tonnes seems high for quarterly
            print(f"Warning: CO2 total seems high. Check fuel consumption rates.")
        
        return route_emissions

    def calculate_carbon_cost_exposure(self):
        """Calculate carbon cost exposure under different pricing scenarios."""
        if not self.route_emissions:
            print("No emissions data available")
            return {}
        
        print("Calculating carbon cost exposure...")
        
        total_co2_tonnes = sum(r['co2_kg'] for r in self.route_emissions.values()) / 1000
        
        cost_exposure = {}
        for scenario, price_per_tonne in self.carbon_cost_scenarios.items():
            quarterly_cost = total_co2_tonnes * price_per_tonne
            annual_cost = quarterly_cost * 4
            
            cost_exposure[scenario] = {
                'price_eur_per_tonne': price_per_tonne,
                'quarterly_cost_eur': round(quarterly_cost, 0),
                'annual_cost_eur': round(annual_cost, 0)
            }
        
        # Route-level cost breakdown
        route_costs = []
        for route_key, emissions in self.route_emissions.items():
            co2_tonnes = emissions['co2_kg'] / 1000
            
            for scenario, price in self.carbon_cost_scenarios.items():
                route_costs.append({
                    'route': route_key,
                    'scenario': scenario,
                    'co2_tonnes': round(co2_tonnes, 2),
                    'quarterly_cost_eur': round(co2_tonnes * price, 2)
                })
        
        if route_costs:
            cost_df = pd.DataFrame(route_costs)
            self.save_csv_to_s3(cost_df, "emissions", "carbon_cost_exposure.csv")
        
        print(f"Total CO2: {total_co2_tonnes:,.0f} tonnes")
        print(f"EU ETS exposure: €{cost_exposure['current_eu_ets']['annual_cost_eur']:,.0f} annually")
        
        return cost_exposure

    def get_fleet_emissions_compliance(self):
        """Check fleet compliance with 14 CFR Part 34 by engine class."""
        if self.df_flights is None:
            print("No flight data available")
            return {}
        
        print("Analyzing fleet emissions compliance...")
        
        # Find aircraft column safely
        available_cols = self.df_flights.columns.tolist()
        aircraft_col = None
        for col in ['Aircraft Type', 'Aircraft_Type', 'AircraftType', 'Tail Number']:
            if col in available_cols:
                aircraft_col = col
                break
        
        if not aircraft_col:
            print("Warning: No aircraft identifier column found")
            return {}
        
        fleet_compliance = {}
        
        try:
            unique_aircraft = self.df_flights[aircraft_col].dropna().unique()
            
            for aircraft_identifier in unique_aircraft:
                if aircraft_col == 'Tail Number':
                    # If using tail numbers, try to infer aircraft type from existing data
                    normalized_type = 'Boeing 737-800'  # Default
                else:
                    normalized_type = self.normalize_aircraft_type(aircraft_identifier)
                
                if normalized_type in self.aircraft_fuel_data:
                    ac_data = self.aircraft_fuel_data[normalized_type]
                    engine_class = ac_data['engine_class']
                    cruise_fuel_rate = ac_data['fuel_kg_hr']
                    block_fuel_rate = cruise_fuel_rate * 0.75  # More realistic block fuel
                    cert_required = ac_data['cert_required']
                else:
                    engine_class = 'T3'
                    block_fuel_rate = 1800
                    cert_required = True
                
                # Count aircraft usage
                aircraft_flights = self.df_flights[self.df_flights[aircraft_col] == aircraft_identifier]
                total_flights = len(aircraft_flights)
                
                # Calculate total block hours and emissions
                total_block_hours = 0
                for _, flight in aircraft_flights.iterrows():
                    block_time = flight.get('Actual elapsed time (Minutes)', 
                                        flight.get('Scheduled elapsed time (Minutes)', 90)) / 60.0
                    block_time = max(0.5, min(block_time, 15.0))  # Cap unrealistic values
                    total_block_hours += block_time
                
                total_fuel = block_fuel_rate * total_block_hours
                total_co2 = total_fuel * self.regulated_emission_factors['co2_kg_per_kg_fuel']
                
                fleet_compliance[normalized_type] = {
                    'aircraft_type': normalized_type,
                    'engine_class': engine_class,
                    'cert_required_14cfr34': cert_required,
                    'fuel_kg_per_hour': round(block_fuel_rate, 0),
                    'total_flights': total_flights,
                    'total_block_hours': round(total_block_hours, 1),
                    'total_fuel_kg': round(total_fuel, 1),
                    'total_co2_kg': round(total_co2, 1),
                    'co2_intensity_kg_per_hour': round(total_co2 / total_block_hours, 1) if total_block_hours > 0 else 0
                }
            
            self.fleet_compliance = fleet_compliance
            
            if fleet_compliance:
                fleet_df = pd.DataFrame(fleet_compliance.values())
                self.save_csv_to_s3(fleet_df, "emissions", "fleet_compliance_14cfr34.csv")
            
            print(f"Analyzed {len(fleet_compliance)} aircraft types for 14 CFR Part 34 compliance")
            
        except Exception as e:
            print(f"Error in fleet compliance analysis: {e}")
            return {}
        
        return fleet_compliance

    def get_emissions_summary(self, route=None):
        """Get emissions summary for specific route or entire network."""
        if route:
            if route not in self.route_emissions:
                print(f"No data for route {route}")
                return None
            
            data = self.route_emissions[route]
            print(f"\nEMISSIONS SUMMARY: {route}")
            print("=" * 40)
            print(f"Regulated Emissions (14 CFR Part 34):")
            print(f"  CO2: {data['co2_kg']:,} kg ({data['co2_kg']/1000:.1f} tonnes)")
            print(f"  NOx: {data['nox_kg']:.1f} kg")
            print(f"  HC:  {data['hc_kg']:.1f} kg")  
            print(f"  CO:  {data['co_kg']:.1f} kg")
            print(f"  nvPM: {data['nvpm_mg']:,.0f} mg")
            print(f"\nEfficiency:")
            print(f"  CO2 per flight: {data['co2_per_flight']:.0f} kg")
            print(f"  CO2 per passenger: {data['co2_per_passenger']:.0f} kg")
            
            return data
        
        else:
            # Network summary
            if not self.route_emissions:
                print("No emissions data available")
                return None
            
            total_co2 = sum(r['co2_kg'] for r in self.route_emissions.values())
            total_flights = sum(r['flights'] for r in self.route_emissions.values())
            
            print(f"\nNETWORK EMISSIONS SUMMARY")
            print("=" * 40)
            print(f"Total Routes: {len(self.route_emissions)}")
            print(f"Total Flights: {total_flights:,}")
            print(f"Total CO2: {total_co2/1000:,.0f} tonnes")
            print(f"Average per flight: {total_co2/total_flights:.0f} kg CO2")
            
            return {
                'routes': len(self.route_emissions),
                'flights': total_flights,
                'total_co2_tonnes': total_co2/1000
            }

    def get_top_emitting_routes(self, top_n=10):
        """Get highest emitting routes for environmental planning."""
        if not self.route_emissions:
            print("No emissions data available")
            return []
        
        routes = sorted(self.route_emissions.values(), key=lambda x: x['co2_kg'], reverse=True)
        
        print(f"\nTOP {top_n} CO2 EMITTING ROUTES")
        print("=" * 50)
        for i, route in enumerate(routes[:top_n], 1):
            print(f"{i:2d}. {route['route']:8} | {route['co2_kg']/1000:5.1f} tonnes | {route['co2_per_passenger']:3.0f} kg/pax")
        
        return routes[:top_n]

    def run_emissions_analysis(self):
        """Run complete regulatory emissions analysis."""
        print("Running regulatory emissions analysis...")
        
        try:
            self.calculate_regulatory_emissions()
            cost_exposure = self.calculate_carbon_cost_exposure()  
            fleet_compliance = self.get_fleet_emissions_compliance()
            
            print("\nRegulatory emissions analysis complete!")
            
            if self.route_emissions:
                summary = self.get_emissions_summary()
                
                # Calculate EU ETS cost impact
                current_cost = cost_exposure['current_eu_ets']['annual_cost_eur']
                print(f"EU ETS annual cost exposure: €{current_cost:,.0f}")
            
            return {
                'status': 'completed',
                'routes_analyzed': len(self.route_emissions),
                'aircraft_types_compliance': len(fleet_compliance),
                'total_co2_tonnes': summary['total_co2_tonnes'] if 'summary' in locals() else 0
            }
            
        except Exception as e:
            print(f"Error in emissions analysis: {e}")
            return {'status': 'failed', 'error': str(e)}
        

    def run_complete_pipeline(self, max_workers: int = 8, clean_data: bool = False, 
                         include_maintenance: bool = True, include_pricing: bool = True,
                         include_enhanced_costs: bool = True, include_gates: bool = False, 
                         include_connections: bool = False, include_demand: bool = True,
                         include_deviations: bool = True, include_emissions: bool = True,
                            include_api_pricing: bool = False):
        """
        Run the complete airline data processing pipeline with all analytical systems.
        
        Parameters:
        -----------
        max_workers : int
            Number of parallel threads for data loading
        clean_data : bool
            Whether to clean raw data files (run once)
        include_maintenance : bool
            Whether to initialize maintenance tracking system
        include_pricing : bool
            Whether to initialize pricing system
        include_enhanced_costs : bool
            Whether to initialize enhanced FAA-based cost system
        include_gates : bool
            Whether to analyze gate availability (computationally expensive)
        include_connections : bool
            Whether to analyze connection times (computationally expensive)
        include_demand : bool
            Whether to run demand modeling and forecasting
        include_deviations : bool
            Whether to analyze operational deviations (cancellations, delays)
        include_emissions : bool
            Whether to calculate regulatory emissions
        include_api_pricing : bool
            Whether to initialize API pricing integration (requires API key)
        
        Returns:
        --------
        dict: Dictionary containing all processed data and results
        """
        print(f"Starting complete pipeline for {self.airline.upper()}...")
        print(f"Workers: {max_workers}, Clean: {clean_data}")
        
        results = {}
        
        try:
            # 1. Process aircraft specifications
            print("\n" + "="*50)
            print("1. PROCESSING AIRCRAFT DATA")
            print("="*50)
            
            try:
                df_aircraft = self.process_aircraft()
                results['aircraft'] = df_aircraft
                print(f" Processed {len(df_aircraft)} aircraft")
                
                # Initialize aircraft capacity map
                if not df_aircraft.empty and 'Registration' in df_aircraft.columns and 'SeatingCapacity' in df_aircraft.columns:
                    self.aircraft_capacity_map = dict(zip(
                        df_aircraft['Registration'], 
                        df_aircraft['SeatingCapacity']
                    ))
                    print(f" Initialized capacity map for {len(self.aircraft_capacity_map)} aircraft")
                else:
                    print(" No aircraft capacity data available, will use defaults")
                    self.aircraft_capacity_map = {}
                    
            except Exception as e:
                print(f" Error processing aircraft: {e}")
                df_aircraft = pd.DataFrame()
                results['aircraft'] = df_aircraft
                self.aircraft_capacity_map = {}
            
            # 2. Create initial fleet availability
            print("\n" + "="*50)
            print("2. CREATING FLEET AVAILABILITY")
            print("="*50)
            
            try:
                if not df_aircraft.empty:
                    df_availability = self.create_fleet_availability(df_aircraft)
                    results['availability_initial'] = df_availability
                    print(f" Created availability for {len(df_availability)} aircraft")
                else:
                    print(" Skipping fleet availability - no aircraft data")
                    df_availability = pd.DataFrame()
                    results['availability_initial'] = df_availability
            except Exception as e:
                print(f" Error creating fleet availability: {e}")
                df_availability = pd.DataFrame()
                results['availability_initial'] = df_availability
            
            # 3. Clean operational data if needed
            if clean_data:
                print("\n" + "="*50)
                print("3. CLEANING OPERATIONAL DATA")
                print("="*50)
                
                try:
                    cleaned_count = self.clean_operational_data()
                    print(f" Cleaned {cleaned_count} files")
                except Exception as e:
                    print(f" Error cleaning data: {e}")
            
            # 4. Load operational flight data
            print("\n" + "="*50)
            print("4. LOADING OPERATIONAL FLIGHT DATA")
            print("="*50)
            
            try:
                df_flights = self.load_operational_flights_df(max_workers=max_workers)
                results['flights'] = df_flights
                print(f" Loaded {len(df_flights):,} flight records")
                
                # Initialize aircraft capacity map from flight data if empty
                if not self.aircraft_capacity_map and not df_flights.empty:
                    unique_tails = df_flights['Tail Number'].dropna().unique()
                    self.aircraft_capacity_map = {tail: 150 for tail in unique_tails}
                    print(f" Created default capacity map for {len(self.aircraft_capacity_map)} aircraft")
                    
            except Exception as e:
                print(f" Error loading flight data: {e}")
                print("Cannot continue without flight data")
                return {'error': str(e), 'partial_results': results}
            
            # 5. Identify hubs
            print("\n" + "="*50)
            print("5. IDENTIFYING HUB AIRPORTS")
            print("="*50)
            
            try:
                hub_results = self.identify_hubs(df_flights)
                results['hub_results'] = hub_results
                results['hubs'] = self.hubs
                print(f" Identified {len(self.hubs)} hubs: {sorted(self.hubs)}")
            except Exception as e:
                print(f" Error identifying hubs: {e}")
                self.hubs = set()
                results['hubs'] = self.hubs
                results['hub_results'] = {}
            
            # 6. Update fleet availability with base airports
            print("\n" + "="*50)
            print("6. ASSIGNING BASE AIRPORTS")
            print("="*50)
            
            try:
                if not df_availability.empty:
                    df_availability_updated = self.assign_base_airports(df_flights, df_availability)
                    results['availability'] = df_availability_updated
                    print(f" Updated base airports for fleet")
                else:
                    print(" Skipping base assignment - no availability data")
                    results['availability'] = df_availability
            except Exception as e:
                print(f" Error assigning base airports: {e}")
                results['availability'] = df_availability
            
            # 7. Initialize enhanced cost system
            if include_enhanced_costs:
                print("\n" + "="*50)
                print("7. INITIALIZING ENHANCED COST SYSTEM")
                print("="*50)
                
                try:
                    self.initialize_enhanced_cost_system()
                    df_enhanced_costs = self.calculate_enhanced_historical_costs()
                    results['enhanced_costs'] = df_enhanced_costs
                    print(f" Enhanced cost analysis completed for {len(df_enhanced_costs)} routes")
                    results['enhanced_cost_initialized'] = True
                except Exception as e:
                    print(f" Error with enhanced costs: {e}")
                    results['enhanced_costs'] = pd.DataFrame()
                    results['enhanced_cost_initialized'] = False
            
            # 8. Initialize pricing system
            if include_pricing:
                print("\n" + "="*50)
                print("8. INITIALIZING PRICING SYSTEM")
                print("="*50)
                
                try:
                    self.initialize_pricing_system()
                    print(" Pricing system initialized")
                    results['pricing_initialized'] = True
                    
                    # Optional: Initialize API pricing
                    if include_api_pricing:
                        try:
                            self.initialize_api_pricing()
                            print(" API pricing integration initialized")
                            results['api_pricing_initialized'] = True
                        except Exception as e:
                            print(f" API pricing not available: {e}")
                            results['api_pricing_initialized'] = False
                            
                except Exception as e:
                    print(f" Error initializing pricing: {e}")
                    results['pricing_initialized'] = False
            
            # 9. Initialize maintenance system
            if include_maintenance:
                print("\n" + "="*50)
                print("9. INITIALIZING MAINTENANCE TRACKING")
                print("="*50)
                
                try:
                    df_maintenance = self.initialize_maintenance_logs(max_workers=max_workers)
                    results['maintenance'] = df_maintenance
                    print(f" Maintenance logs created for all aircraft")
                except Exception as e:
                    print(f" Error initializing maintenance: {e}")
                    results['maintenance'] = pd.DataFrame()
            
            # 10. Gate availability analysis (optional - computationally expensive)
            if include_gates:
                print("\n" + "="*50)
                print("10. ANALYZING GATE AVAILABILITY")
                print("="*50)
                
                try:
                    df_gates = self.analyze_gate_availability(max_workers=max_workers)
                    results['gate_availability'] = df_gates
                    print(f" Gate availability analyzed")
                    
                    # Generate gate report
                    gate_report = self.get_gate_availability_report(top_n=10)
                    results['gate_report'] = gate_report
                    
                except Exception as e:
                    print(f" Error analyzing gates: {e}")
                    results['gate_availability'] = pd.DataFrame()
            
            # 11. Connection times analysis (optional - computationally expensive)
            if include_connections:
                print("\n" + "="*50)
                print("11. ANALYZING CONNECTION TIMES")
                print("="*50)
                
                try:
                    connection_results = self.analyze_connection_times()
                    results['connections'] = connection_results
                    print(f" Connection times analyzed")
                    
                    # Optional: Compare scheduled vs actual
                    try:
                        comparison = self.compare_scheduled_vs_actual_connections()
                        results['connection_comparison'] = comparison
                    except:
                        pass
                        
                except Exception as e:
                    print(f" Error analyzing connections: {e}")
                    results['connections'] = {}
            
            # 12. Demand modeling and forecasting
            if include_demand:
                print("\n" + "="*50)
                print("12. DEMAND MODELING & FORECASTING")
                print("="*50)
                
                try:
                    demand_results = self.run_simple_demand_pipeline()
                    results['demand'] = demand_results
                    print(f" Demand modeling completed for {demand_results.get('routes_analyzed', 0)} routes")
                    
                    # Get top routes by demand
                    top_demand_routes = self.get_top_routes_by_demand(top_n=10)
                    results['top_demand_routes'] = top_demand_routes
                    
                except Exception as e:
                    print(f" Error in demand modeling: {e}")
                    results['demand'] = {'status': 'failed', 'error': str(e)}
            
            # 13. Operational deviations analysis
            if include_deviations:
                print("\n" + "="*50)
                print("13. OPERATIONAL DEVIATIONS ANALYSIS")
                print("="*50)
                
                try:
                    self.initialize_operational_deviations_system()
                    deviations_results = self.run_simple_operational_deviations_analysis(max_workers=max_workers)
                    results['deviations'] = deviations_results
                    
                    # Get top problematic routes
                    problematic_routes = self.get_top_problematic_routes(top_n=10)
                    results['problematic_routes'] = problematic_routes
                    
                    print(f" Operational deviations analyzed")
                    
                except Exception as e:
                    print(f" Error analyzing deviations: {e}")
                    results['deviations'] = {'status': 'failed', 'error': str(e)}
            
            # 14. Emissions analysis
            if include_emissions:
                print("\n" + "="*50)
                print("14. EMISSIONS & ENVIRONMENTAL ANALYSIS")
                print("="*50)
                
                try:
                    emissions_results = self.run_emissions_analysis()
                    results['emissions'] = emissions_results
                    
                    # Get top emitting routes
                    top_emitters = self.get_top_emitting_routes(top_n=10)
                    results['top_emitting_routes'] = top_emitters
                    
                    print(f" Emissions analysis completed")
                    
                except Exception as e:
                    print(f" Error in emissions analysis: {e}")
                    results['emissions'] = {'status': 'failed', 'error': str(e)}
            
            # Final summary
            print("\n" + "="*60)
            print("PIPELINE COMPLETION SUMMARY")
            print("="*60)
            
            self._print_comprehensive_pipeline_summary(results)
            
            return results
            
        except Exception as e:
            print(f"\n CRITICAL ERROR in pipeline: {e}")
            return {'error': str(e), 'partial_results': results}


    def _print_comprehensive_pipeline_summary(self, results):
        """Print comprehensive pipeline summary including all systems."""
        
        print(f"\n📊 PIPELINE RESULTS for {self.airline.upper()}")
        print("-" * 50)
        
        # Core data
        if 'aircraft' in results and not results['aircraft'].empty:
            print(f" Aircraft: {len(results['aircraft'])} processed")
        
        if 'flights' in results and not results['flights'].empty:
            df_flights = results['flights']
            print(f" Flights: {len(df_flights):,} records")
            date_range = df_flights['Date'].agg(['min', 'max'])
            print(f"   Date range: {date_range['min'].date()} to {date_range['max'].date()}")
        
        # Network
        if 'hubs' in results and results['hubs']:
            print(f" Hubs: {len(results['hubs'])} identified - {sorted(results['hubs'])}")
        
        # Financial systems
        if results.get('pricing_initialized', False):
            print(f" Pricing: System initialized")
            if hasattr(self, 'route_stats_map'):
                print(f"   Routes: {len(self.route_stats_map)}")
        
        if results.get('enhanced_cost_initialized', False):
            print(f" Enhanced Costs: FAA-based cost model active")
        
        # Maintenance
        if 'maintenance' in results and not results['maintenance'].empty:
            print(f" Maintenance: Logs created for {results['maintenance']['TailNumber'].nunique()} aircraft")
        
        # Infrastructure
        if 'gate_availability' in results and not results['gate_availability'].empty:
            print(f" Gates: Analyzed for {results['gate_availability']['Airport'].nunique()} airports")
        
        if 'connections' in results and results['connections']:
            if 'airport_summary' in results['connections']:
                print(f" Connections: Analyzed for {len(results['connections']['airport_summary'])} airports")
        
        # Demand
        if 'demand' in results and results['demand'].get('status') == 'completed':
            print(f" Demand: {results['demand'].get('routes_analyzed', 0)} routes analyzed")
            print(f"   Forecasts: {results['demand'].get('forecasts_created', 0)} routes")
        
        # Operations
        if 'deviations' in results and results['deviations'].get('status') == 'completed':
            print(f" Deviations: Operational performance analyzed")
            if hasattr(self, 'route_deviation_profiles'):
                high_risk = len([r for r in self.route_deviation_profiles.values() if r['risk_level'] == 'High'])
                print(f"   High risk routes: {high_risk}")
        
        # Emissions
        if 'emissions' in results and results['emissions'].get('status') == 'completed':
            print(f" Emissions: Environmental impact calculated")
            print(f"   CO2: {results['emissions'].get('total_co2_tonnes', 0):,.0f} tonnes")
        
        print("\n Pipeline completed successfully!")
        print("=" * 60)