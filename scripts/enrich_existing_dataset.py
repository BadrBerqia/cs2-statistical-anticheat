#!/usr/bin/env python3
"""
CS2 Dataset Enrichment Script
==============================
This script takes your existing dataset with Steam IDs and VAC ban status,
and enriches it with full player statistics from the Steam API.

Usage:
    python enrich_existing_dataset.py

Input:  nouveaux_joueurs.csv (your existing file with steam_id, vac_banned, total_playtime_cs2)
Output: cs2_enriched_dataset.csv (full 35+ features per player)

Requirements:
    pip install requests pandas tqdm --break-system-packages
"""

import requests
import pandas as pd
import numpy as np
import time
import os
import json
import logging
from datetime import datetime
from typing import Dict, Optional, Any
from dataclasses import dataclass, asdict, fields
from tqdm import tqdm

# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class Config:
    """Configuration settings."""
    # YOUR API KEY - Already from your original script
    API_KEY: str = "921587A61F2BE1FB4548BCE336C7FBF9"
    
    # Input/Output files
    INPUT_FILE: str = "collected_cheaters.csv"
    OUTPUT_FILE: str = "enriched_cheaters.csv"
    CHECKPOINT_FILE: str = "enrichment_checkpoint.json"
    LOG_FILE: str = "enrichment.log"
    
    # API settings
    CS2_APP_ID: int = 730
    REQUEST_DELAY: float = 1.0  # Be polite to Steam API
    REQUEST_TIMEOUT: int = 15
    MAX_RETRIES: int = 3
    
    # Progress saving
    SAVE_INTERVAL: int = 100  # Save every N players
    
    # Data quality (set to 0 to keep all players, filter later)
    MIN_KILLS: int = 0
    MIN_PLAYTIME_HOURS: int = 0
    MIN_ROUNDS_PLAYED: int = 0


# ============================================================================
# DATA STRUCTURE
# ============================================================================

@dataclass
class PlayerStats:
    """Complete player statistics."""
    # Identifiers
    steam_id: str
    
    # Target variable (from your existing data)
    vac_banned: int = 0
    number_of_vac_bans: int = 0
    days_since_last_ban: int = 0
    
    # Account info
    games_owned: int = 0
    profile_created: int = 0
    profile_public: int = 0  # 1 if public, 0 if private
    
    # Raw statistics
    total_kills: int = 0
    total_deaths: int = 0
    total_time_played: int = 0
    total_wins: int = 0
    total_rounds_played: int = 0
    total_shots_fired: int = 0
    total_shots_hit: int = 0
    total_kills_headshot: int = 0
    total_mvps: int = 0
    total_matches_won: int = 0
    total_matches_played: int = 0
    total_damage_done: int = 0
    total_money_earned: int = 0
    total_planted_bombs: int = 0
    total_defused_bombs: int = 0
    
    # Computed performance metrics
    kill_death_ratio: float = 0.0
    win_ratio: float = 0.0
    headshot_ratio: float = 0.0
    total_accuracy: float = 0.0
    wins_per_hour: float = 0.0
    mvp_per_round: float = 0.0
    headshots_per_round: float = 0.0
    kills_per_round: float = 0.0
    damage_per_round: float = 0.0
    
    # Weapon accuracies
    accuracy_ak47: float = 0.0
    accuracy_m4a1: float = 0.0
    accuracy_awp: float = 0.0
    accuracy_deagle: float = 0.0
    accuracy_glock: float = 0.0
    accuracy_hkp2000: float = 0.0
    accuracy_p250: float = 0.0
    accuracy_fiveseven: float = 0.0
    accuracy_tec9: float = 0.0
    accuracy_elite: float = 0.0
    accuracy_aug: float = 0.0
    accuracy_sg556: float = 0.0
    accuracy_famas: float = 0.0
    accuracy_galilar: float = 0.0
    accuracy_ssg08: float = 0.0
    accuracy_scar20: float = 0.0
    accuracy_g3sg1: float = 0.0
    accuracy_mac10: float = 0.0
    accuracy_mp9: float = 0.0
    accuracy_mp7: float = 0.0
    accuracy_ump45: float = 0.0
    accuracy_p90: float = 0.0
    accuracy_bizon: float = 0.0
    accuracy_nova: float = 0.0
    accuracy_xm1014: float = 0.0
    accuracy_sawedoff: float = 0.0
    accuracy_mag7: float = 0.0
    accuracy_m249: float = 0.0
    accuracy_negev: float = 0.0


# ============================================================================
# STEAM API CLIENT
# ============================================================================

class SteamAPIClient:
    """Client for Steam Web API."""
    
    BASE_URL = "http://api.steampowered.com"
    
    def __init__(self, api_key: str, timeout: int = 15, max_retries: int = 3):
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self.session = requests.Session()
        self.logger = logging.getLogger(__name__)
    
    def _request(self, url: str, params: Dict) -> Optional[Dict]:
        """Make API request with retries."""
        params['key'] = self.api_key
        
        for attempt in range(self.max_retries):
            try:
                response = self.session.get(url, params=params, timeout=self.timeout)
                
                if response.status_code == 200:
                    return response.json()
                elif response.status_code == 429:
                    wait = (attempt + 1) * 30
                    self.logger.warning(f"Rate limited, waiting {wait}s...")
                    time.sleep(wait)
                elif response.status_code in [403, 500]:
                    return None  # Private profile or server error
                    
            except requests.exceptions.RequestException as e:
                self.logger.debug(f"Request error: {e}")
                
            if attempt < self.max_retries - 1:
                time.sleep(2 ** attempt)
        
        return None
    
    def get_player_bans(self, steam_id: str) -> Optional[Dict]:
        """Get VAC ban info."""
        url = f"{self.BASE_URL}/ISteamUser/GetPlayerBans/v1/"
        data = self._request(url, {'steamids': steam_id})
        if data and 'players' in data and data['players']:
            return data['players'][0]
        return None
    
    def get_player_summary(self, steam_id: str) -> Optional[Dict]:
        """Get profile summary."""
        url = f"{self.BASE_URL}/ISteamUser/GetPlayerSummaries/v2/"
        data = self._request(url, {'steamids': steam_id})
        if data and 'response' in data and 'players' in data['response']:
            players = data['response']['players']
            return players[0] if players else None
        return None
    
    def get_owned_games(self, steam_id: str) -> Optional[Dict]:
        """Get owned games count."""
        url = f"{self.BASE_URL}/IPlayerService/GetOwnedGames/v1/"
        params = {
            'steamid': steam_id,
            'include_appinfo': 0,
            'include_played_free_games': 1
        }
        data = self._request(url, params)
        if data and 'response' in data:
            return data['response']
        return None
    
    def get_user_stats(self, steam_id: str, app_id: int = 730) -> Optional[Dict]:
        """Get CS2 game statistics."""
        url = f"{self.BASE_URL}/ISteamUserStats/GetUserStatsForGame/v2/"
        params = {'steamid': steam_id, 'appid': app_id}
        data = self._request(url, params)
        
        if data and 'playerstats' in data and 'stats' in data['playerstats']:
            # Convert to dict for easy access
            return {stat['name']: stat['value'] for stat in data['playerstats']['stats']}
        return None


# ============================================================================
# DATA PROCESSOR
# ============================================================================

class DataProcessor:
    """Process API data into features."""
    
    WEAPONS = [
        'ak47', 'm4a1', 'awp', 'deagle', 'glock', 'hkp2000', 'p250',
        'fiveseven', 'tec9', 'elite', 'aug', 'sg556', 'famas', 'galilar',
        'ssg08', 'scar20', 'g3sg1', 'mac10', 'mp9', 'mp7', 'ump45',
        'p90', 'bizon', 'nova', 'xm1014', 'sawedoff', 'mag7', 'm249', 'negev'
    ]
    
    @staticmethod
    def safe_div(a: float, b: float) -> float:
        """Safe division."""
        return a / b if b and b > 0 else 0.0
    
    def compute_accuracy(self, stats: Dict, weapon: str) -> float:
        """Compute weapon accuracy."""
        hits = stats.get(f'total_hits_{weapon}', 0)
        shots = stats.get(f'total_shots_{weapon}', 0)
        return self.safe_div(hits, shots)
    
    def process(
        self,
        steam_id: str,
        existing_vac: int,
        bans: Optional[Dict],
        summary: Optional[Dict],
        games: Optional[Dict],
        stats: Optional[Dict]
    ) -> PlayerStats:
        """Process all data into PlayerStats."""
        
        player = PlayerStats(steam_id=steam_id)
        
        # Use existing VAC status as fallback, but prefer fresh data
        player.vac_banned = existing_vac
        
        # Ban info (if available, update with fresh data)
        if bans:
            player.vac_banned = 1 if bans.get('VACBanned', False) else 0
            player.number_of_vac_bans = bans.get('NumberOfVACBans', 0)
            player.days_since_last_ban = bans.get('DaysSinceLastBan', 0)
        
        # Profile info
        if summary:
            player.profile_public = 1 if summary.get('communityvisibilitystate') == 3 else 0
            player.profile_created = summary.get('timecreated', 0)
        
        # Games owned
        if games:
            player.games_owned = games.get('game_count', 0)
        
        # Game stats (the main features)
        if stats:
            # Raw stats
            player.total_kills = stats.get('total_kills', 0)
            player.total_deaths = stats.get('total_deaths', 0)
            player.total_time_played = stats.get('total_time_played', 0)
            player.total_wins = stats.get('total_wins', 0)
            player.total_rounds_played = stats.get('total_rounds_played', 0)
            player.total_shots_fired = stats.get('total_shots_fired', 0)
            player.total_shots_hit = stats.get('total_shots_hit', 0)
            player.total_kills_headshot = stats.get('total_kills_headshot', 0)
            player.total_mvps = stats.get('total_mvps', 0)
            player.total_matches_won = stats.get('total_matches_won', 0)
            player.total_matches_played = stats.get('total_matches_played', 0)
            player.total_damage_done = stats.get('total_damage_done', 0)
            player.total_money_earned = stats.get('total_money_earned', 0)
            player.total_planted_bombs = stats.get('total_planted_bombs', 0)
            player.total_defused_bombs = stats.get('total_defused_bombs', 0)
            
            # Computed ratios
            playtime_hours = player.total_time_played / 3600 if player.total_time_played > 0 else 0
            
            player.kill_death_ratio = self.safe_div(player.total_kills, player.total_deaths)
            player.win_ratio = self.safe_div(player.total_wins, player.total_rounds_played)
            player.headshot_ratio = self.safe_div(player.total_kills_headshot, player.total_kills)
            player.total_accuracy = self.safe_div(player.total_shots_hit, player.total_shots_fired)
            player.wins_per_hour = self.safe_div(player.total_wins, playtime_hours)
            player.mvp_per_round = self.safe_div(player.total_mvps, player.total_rounds_played)
            player.headshots_per_round = self.safe_div(player.total_kills_headshot, player.total_rounds_played)
            player.kills_per_round = self.safe_div(player.total_kills, player.total_rounds_played)
            player.damage_per_round = self.safe_div(player.total_damage_done, player.total_rounds_played)
            
            # Weapon accuracies
            for weapon in self.WEAPONS:
                acc = self.compute_accuracy(stats, weapon)
                setattr(player, f'accuracy_{weapon}', acc)
        
        return player


# ============================================================================
# ENRICHMENT ENGINE
# ============================================================================

class DatasetEnricher:
    """Main enrichment orchestrator."""
    
    def __init__(self, config: Config):
        self.config = config
        self.api = SteamAPIClient(
            api_key=config.API_KEY,
            timeout=config.REQUEST_TIMEOUT,
            max_retries=config.MAX_RETRIES
        )
        self.processor = DataProcessor()
        self.logger = self._setup_logging()
        
        # State
        self.enriched_data = []
        self.processed_ids = set()
        
        # Stats
        self.stats = {
            'total': 0,
            'success_full': 0,      # Got all data
            'success_partial': 0,   # Got some data (private profile)
            'private_profiles': 0,
            'api_errors': 0,
            'cheaters': 0,
            'legitimate': 0
        }
    
    def _setup_logging(self) -> logging.Logger:
        """Setup logging."""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(self.config.LOG_FILE),
                logging.StreamHandler()
            ]
        )
        return logging.getLogger(__name__)
    
    def load_existing_data(self) -> pd.DataFrame:
        """Load the existing dataset."""
        self.logger.info(f"Loading existing data from {self.config.INPUT_FILE}...")
        
        df = pd.read_csv(self.config.INPUT_FILE)
        
        self.logger.info(f"  Total players: {len(df)}")
        self.logger.info(f"  Cheaters (VAC banned): {df['vac_banned'].sum()}")
        self.logger.info(f"  Legitimate: {len(df) - df['vac_banned'].sum()}")
        
        return df
    
    def load_checkpoint(self) -> set:
        """Load checkpoint if exists."""
        if not os.path.exists(self.config.CHECKPOINT_FILE):
            return set()
        
        try:
            with open(self.config.CHECKPOINT_FILE, 'r') as f:
                checkpoint = json.load(f)
            
            processed = set(checkpoint.get('processed_ids', []))
            self.stats = checkpoint.get('stats', self.stats)
            
            # Load existing enriched data
            if os.path.exists(self.config.OUTPUT_FILE):
                df = pd.read_csv(self.config.OUTPUT_FILE)
                self.enriched_data = df.to_dict('records')
            
            self.logger.info(f"Loaded checkpoint: {len(processed)} already processed")
            return processed
            
        except Exception as e:
            self.logger.error(f"Checkpoint load error: {e}")
            return set()
    
    def save_checkpoint(self):
        """Save progress."""
        try:
            # Save checkpoint
            with open(self.config.CHECKPOINT_FILE, 'w') as f:
                json.dump({
                    'processed_ids': list(self.processed_ids),
                    'stats': self.stats,
                    'timestamp': datetime.now().isoformat()
                }, f)
            
            # Save enriched data
            if self.enriched_data:
                df = pd.DataFrame(self.enriched_data)
                df.to_csv(self.config.OUTPUT_FILE, index=False)
                
        except Exception as e:
            self.logger.error(f"Checkpoint save error: {e}")
    
    def enrich_player(self, steam_id: str, existing_vac: int) -> Optional[Dict]:
        """Enrich a single player with full stats."""
        self.stats['total'] += 1
        
        # Get ban info (usually accessible)
        bans = self.api.get_player_bans(steam_id)
        
        # Get profile summary
        summary = self.api.get_player_summary(steam_id)
        
        # Check if profile is public
        is_public = summary and summary.get('communityvisibilitystate') == 3
        
        if not is_public:
            self.stats['private_profiles'] += 1
            # Still create record with available data
            player = self.processor.process(steam_id, existing_vac, bans, summary, None, None)
            self.stats['success_partial'] += 1
        else:
            # Get full data
            games = self.api.get_owned_games(steam_id)
            stats = self.api.get_user_stats(steam_id, self.config.CS2_APP_ID)
            
            player = self.processor.process(steam_id, existing_vac, bans, summary, games, stats)
            
            if stats:
                self.stats['success_full'] += 1
            else:
                self.stats['success_partial'] += 1
        
        # Track cheater stats
        if player.vac_banned:
            self.stats['cheaters'] += 1
        else:
            self.stats['legitimate'] += 1
        
        return asdict(player)
    
    def run(self):
        """Main enrichment loop."""
        print("=" * 60)
        print("CS2 DATASET ENRICHMENT")
        print("=" * 60)
        print(f"Input:  {self.config.INPUT_FILE}")
        print(f"Output: {self.config.OUTPUT_FILE}")
        print("=" * 60)
        
        # Load existing data
        df = self.load_existing_data()
        
        # Load checkpoint
        self.processed_ids = self.load_checkpoint()
        
        # Filter out already processed
        remaining = df[~df['steam_id'].astype(str).isin(self.processed_ids)]
        self.logger.info(f"Remaining to process: {len(remaining)}")
        
        # Progress bar
        pbar = tqdm(
            total=len(df),
            initial=len(self.processed_ids),
            desc="Enriching players",
            unit=" players"
        )
        
        try:
            for idx, row in remaining.iterrows():
                steam_id = str(row['steam_id'])
                existing_vac = int(row['vac_banned'])
                
                # Enrich player
                player_data = self.enrich_player(steam_id, existing_vac)
                
                if player_data:
                    self.enriched_data.append(player_data)
                
                self.processed_ids.add(steam_id)
                pbar.update(1)
                
                # Periodic save
                if len(self.processed_ids) % self.config.SAVE_INTERVAL == 0:
                    self.save_checkpoint()
                    pbar.set_postfix({
                        'full': self.stats['success_full'],
                        'partial': self.stats['success_partial'],
                        'cheaters': self.stats['cheaters']
                    })
                
                # Rate limiting
                time.sleep(self.config.REQUEST_DELAY)
        
        except KeyboardInterrupt:
            self.logger.info("\nInterrupted! Saving progress...")
        
        finally:
            pbar.close()
            self.save_checkpoint()
            self._print_summary()
    
    def _print_summary(self):
        """Print final summary."""
        print("\n" + "=" * 60)
        print("ENRICHMENT COMPLETE")
        print("=" * 60)
        print(f"Total processed:        {self.stats['total']}")
        print(f"Full data collected:    {self.stats['success_full']}")
        print(f"Partial data (private): {self.stats['success_partial']}")
        print(f"Private profiles:       {self.stats['private_profiles']}")
        print("-" * 60)
        print(f"Cheaters (VAC banned):  {self.stats['cheaters']}")
        print(f"Legitimate players:     {self.stats['legitimate']}")
        
        if self.enriched_data:
            df = pd.DataFrame(self.enriched_data)
            
            # Stats on data quality
            has_stats = df['total_kills'] > 0
            print(f"\nPlayers with game stats: {has_stats.sum()} ({has_stats.sum()/len(df)*100:.1f}%)")
            
            # Cheaters with stats
            cheaters_with_stats = df[(df['vac_banned'] == 1) & (df['total_kills'] > 0)]
            print(f"Cheaters with stats:     {len(cheaters_with_stats)}")
        
        print("=" * 60)
        print(f"Output saved to: {self.config.OUTPUT_FILE}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    config = Config()
    
    # Verify input file exists
    if not os.path.exists(config.INPUT_FILE):
        print(f"ERROR: Input file not found: {config.INPUT_FILE}")
        print("Make sure 'nouveaux_joueurs.csv' is in the same directory.")
        return
    
    enricher = DatasetEnricher(config)
    enricher.run()


if __name__ == "__main__":
    main()