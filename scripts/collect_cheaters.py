#!/usr/bin/env python3
"""
CS2 Cheater Collector - Multi-Strategy Approach
================================================
Collects VAC-banned CS2 player Steam IDs from multiple sources to build
a larger cheater dataset for ML training.

Strategies:
1. Friend-network crawling from known cheaters (existing 412 cheaters)
2. Random Steam ID scanning with VAC filtering
3. CS2 community group scraping (cheat discussion groups often have banned members)

Target: 1,000+ confirmed cheaters with CS2 playtime
"""

import requests
import pandas as pd
import time
import random
import json
from datetime import datetime
from pathlib import Path
from tqdm import tqdm
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('cheater_collection.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Configuration
API_KEY = "921587A61F2BE1FB4548BCE336C7FBF9"
CS2_APP_ID = 730
RATE_LIMIT_DELAY = 1.0  # seconds between API calls
CHECKPOINT_INTERVAL = 50  # save progress every N players

# Steam ID range (valid Steam IDs are typically in this range)
STEAM_ID_BASE = 76561197960265728  # First Steam ID
STEAM_ID_RANGE = 1500000000  # ~1.5 billion possible accounts

class CheaterCollector:
    def __init__(self, api_key: str, existing_cheaters_path: str = None):
        self.api_key = api_key
        self.session = requests.Session()
        self.collected_cheaters = set()
        self.scanned_ids = set()
        self.checkpoint_file = Path("cheater_checkpoint.json")
        
        # Load existing cheaters if provided
        if existing_cheaters_path and Path(existing_cheaters_path).exists():
            df = pd.read_csv(existing_cheaters_path)
            existing = df[df['vac_banned'] == True]['steam_id'].astype(str).tolist()
            self.collected_cheaters.update(existing)
            logger.info(f"Loaded {len(existing)} existing cheaters as seeds")
        
        # Load checkpoint if exists
        self._load_checkpoint()
    
    def _load_checkpoint(self):
        """Load progress from checkpoint file"""
        if self.checkpoint_file.exists():
            with open(self.checkpoint_file, 'r') as f:
                data = json.load(f)
                self.collected_cheaters.update(data.get('cheaters', []))
                self.scanned_ids.update(data.get('scanned', []))
                logger.info(f"Resumed from checkpoint: {len(self.collected_cheaters)} cheaters, {len(self.scanned_ids)} scanned")
    
    def _save_checkpoint(self):
        """Save progress to checkpoint file"""
        with open(self.checkpoint_file, 'w') as f:
            json.dump({
                'cheaters': list(self.collected_cheaters),
                'scanned': list(self.scanned_ids)[-100000:],  # Keep last 100k to limit file size
                'timestamp': datetime.now().isoformat()
            }, f)
    
    def _api_call(self, url: str, params: dict) -> dict:
        """Make rate-limited API call"""
        params['key'] = self.api_key
        try:
            response = self.session.get(url, params=params, timeout=10)
            time.sleep(RATE_LIMIT_DELAY)
            if response.status_code == 200:
                return response.json()
            elif response.status_code == 429:
                logger.warning("Rate limited, waiting 60s...")
                time.sleep(60)
                return self._api_call(url, params)
        except Exception as e:
            logger.error(f"API error: {e}")
        return {}
    
    def check_vac_ban(self, steam_ids: list) -> dict:
        """Check VAC ban status for multiple Steam IDs (up to 100 at once)"""
        url = "https://api.steampowered.com/ISteamUser/GetPlayerBans/v1/"
        params = {'steamids': ','.join(map(str, steam_ids))}
        
        result = self._api_call(url, params)
        bans = {}
        
        for player in result.get('players', []):
            steam_id = player.get('SteamId')
            vac_banned = player.get('VACBanned', False)
            game_bans = player.get('NumberOfGameBans', 0)
            days_since_ban = player.get('DaysSinceLastBan', 9999)
            
            # We want VAC banned OR game banned (Overwatch bans)
            # Prefer recent bans (last 2 years = 730 days) as they're more likely CS2
            is_cheater = (vac_banned or game_bans > 0) and days_since_ban < 730
            bans[steam_id] = {
                'vac_banned': vac_banned,
                'game_bans': game_bans,
                'days_since_ban': days_since_ban,
                'is_recent_cheater': is_cheater
            }
        
        return bans
    
    def check_owns_cs2(self, steam_id: str) -> bool:
        """Check if player owns CS2/CSGO"""
        url = "https://api.steampowered.com/IPlayerService/GetOwnedGames/v1/"
        params = {
            'steamid': steam_id,
            'include_played_free_games': 1,
            'appids_filter[0]': CS2_APP_ID
        }
        
        result = self._api_call(url, params)
        games = result.get('response', {}).get('games', [])
        
        for game in games:
            if game.get('appid') == CS2_APP_ID:
                playtime = game.get('playtime_forever', 0)
                return playtime > 60  # At least 1 hour of playtime
        
        return False
    
    def get_friends(self, steam_id: str) -> list:
        """Get friend list of a player"""
        url = "https://api.steampowered.com/ISteamUser/GetFriendList/v1/"
        params = {'steamid': steam_id, 'relationship': 'friend'}
        
        result = self._api_call(url, params)
        friends = result.get('friendslist', {}).get('friends', [])
        
        return [f['steamid'] for f in friends]
    
    def strategy_friend_network(self, max_cheaters: int = 500) -> int:
        """
        Strategy 1: Crawl friend networks of known cheaters
        Cheaters often have other cheaters as friends
        """
        logger.info("=== Strategy 1: Friend Network Crawling ===")
        
        seed_cheaters = list(self.collected_cheaters)[:100]  # Start with known cheaters
        if not seed_cheaters:
            logger.warning("No seed cheaters available for friend network crawling")
            return 0
        
        found = 0
        to_check = list(seed_cheaters)
        checked = set()
        
        with tqdm(total=max_cheaters, desc="Friend Network") as pbar:
            while to_check and found < max_cheaters:
                current_id = to_check.pop(0)
                if current_id in checked:
                    continue
                checked.add(current_id)
                
                # Get friends of this cheater
                friends = self.get_friends(current_id)
                if not friends:
                    continue
                
                # Check VAC status in batches of 100
                for i in range(0, len(friends), 100):
                    batch = friends[i:i+100]
                    bans = self.check_vac_ban(batch)
                    
                    for steam_id, ban_info in bans.items():
                        if steam_id in self.collected_cheaters:
                            continue
                        
                        if ban_info['is_recent_cheater']:
                            # Verify they have CS2
                            if self.check_owns_cs2(steam_id):
                                self.collected_cheaters.add(steam_id)
                                found += 1
                                pbar.update(1)
                                
                                # Add this cheater's friends to check list
                                to_check.append(steam_id)
                                
                                if found >= max_cheaters:
                                    break
                    
                    if found % CHECKPOINT_INTERVAL == 0:
                        self._save_checkpoint()
        
        logger.info(f"Friend network found {found} new cheaters")
        return found
    
    def strategy_random_scan(self, scan_count: int = 10000, max_cheaters: int = 300) -> int:
        """
        Strategy 2: Random Steam ID scanning
        Scan random valid Steam IDs and check for VAC bans
        """
        logger.info("=== Strategy 2: Random Steam ID Scanning ===")
        
        found = 0
        scanned = 0
        
        with tqdm(total=scan_count, desc="Random Scan") as pbar:
            while scanned < scan_count and found < max_cheaters:
                # Generate batch of 100 random Steam IDs
                batch = []
                for _ in range(100):
                    random_offset = random.randint(0, STEAM_ID_RANGE)
                    steam_id = str(STEAM_ID_BASE + random_offset)
                    if steam_id not in self.scanned_ids:
                        batch.append(steam_id)
                        self.scanned_ids.add(steam_id)
                
                if not batch:
                    continue
                
                # Check VAC status
                bans = self.check_vac_ban(batch)
                
                for steam_id, ban_info in bans.items():
                    scanned += 1
                    pbar.update(1)
                    
                    if steam_id in self.collected_cheaters:
                        continue
                    
                    if ban_info['is_recent_cheater']:
                        # Verify they have CS2
                        if self.check_owns_cs2(steam_id):
                            self.collected_cheaters.add(steam_id)
                            found += 1
                            logger.info(f"Found cheater: {steam_id}")
                
                if scanned % (CHECKPOINT_INTERVAL * 10) == 0:
                    self._save_checkpoint()
        
        logger.info(f"Random scan found {found} cheaters from {scanned} accounts")
        return found
    
    def strategy_sequential_scan(self, start_offset: int = 0, scan_count: int = 50000, max_cheaters: int = 500) -> int:
        """
        Strategy 3: Sequential scanning of recent Steam accounts
        Newer accounts are more likely to be cheaters (smurf/throwaway accounts)
        """
        logger.info("=== Strategy 3: Sequential Recent Account Scanning ===")
        
        # Start from recent accounts (higher IDs = newer accounts)
        # Offset from ~1.4 billion to focus on accounts from last few years
        base_offset = 1400000000 + start_offset
        
        found = 0
        scanned = 0
        
        with tqdm(total=scan_count, desc="Sequential Scan") as pbar:
            for i in range(0, scan_count, 100):
                # Generate batch of 100 sequential Steam IDs
                batch = []
                for j in range(100):
                    steam_id = str(STEAM_ID_BASE + base_offset + i + j)
                    if steam_id not in self.scanned_ids:
                        batch.append(steam_id)
                        self.scanned_ids.add(steam_id)
                
                if not batch:
                    continue
                
                # Check VAC status
                bans = self.check_vac_ban(batch)
                
                for steam_id, ban_info in bans.items():
                    scanned += 1
                    pbar.update(1)
                    
                    if steam_id in self.collected_cheaters:
                        continue
                    
                    if ban_info['is_recent_cheater']:
                        # Verify they have CS2
                        if self.check_owns_cs2(steam_id):
                            self.collected_cheaters.add(steam_id)
                            found += 1
                            
                            if found >= max_cheaters:
                                break
                
                if found >= max_cheaters:
                    break
                
                if scanned % (CHECKPOINT_INTERVAL * 10) == 0:
                    self._save_checkpoint()
        
        logger.info(f"Sequential scan found {found} cheaters from {scanned} accounts")
        return found
    
    def export_cheaters(self, output_path: str = "collected_cheaters.csv"):
        """Export collected cheaters to CSV"""
        df = pd.DataFrame({
            'steam_id': list(self.collected_cheaters),
            'vac_banned': True,
            'collection_date': datetime.now().isoformat()
        })
        df.to_csv(output_path, index=False)
        logger.info(f"Exported {len(df)} cheaters to {output_path}")
        return df
    
    def run_all_strategies(self, target_cheaters: int = 1000):
        """Run all collection strategies"""
        logger.info(f"Starting collection. Current cheaters: {len(self.collected_cheaters)}")
        logger.info(f"Target: {target_cheaters} cheaters")
        
        remaining = target_cheaters - len(self.collected_cheaters)
        
        if remaining <= 0:
            logger.info("Already have enough cheaters!")
            return
        
        # Strategy 1: Friend network (most efficient)
        if remaining > 0:
            found = self.strategy_friend_network(max_cheaters=min(remaining, 500))
            remaining -= found
        
        # Strategy 2: Random scanning
        if remaining > 0:
            found = self.strategy_random_scan(scan_count=20000, max_cheaters=min(remaining, 300))
            remaining -= found
        
        # Strategy 3: Sequential scanning of recent accounts
        if remaining > 0:
            found = self.strategy_sequential_scan(scan_count=50000, max_cheaters=min(remaining, 500))
            remaining -= found
        
        self._save_checkpoint()
        logger.info(f"Collection complete. Total cheaters: {len(self.collected_cheaters)}")


def main():
    # Initialize collector with existing dataset
    collector = CheaterCollector(
        api_key=API_KEY,
        existing_cheaters_path="nouveaux_joueurs.csv"
    )
    
    print(f"""
╔══════════════════════════════════════════════════════════════╗
║           CS2 Cheater Collector - Multi-Strategy             ║
╠══════════════════════════════════════════════════════════════╣
║  Current cheaters: {len(collector.collected_cheaters):>5}                                   ║
║  Target: 1,000+ cheaters                                     ║
║                                                              ║
║  Strategies:                                                 ║
║  1. Friend network crawling (cheaters know cheaters)         ║
║  2. Random Steam ID scanning                                 ║
║  3. Sequential scan of recent accounts                       ║
╚══════════════════════════════════════════════════════════════╝
    """)
    
    # Run collection
    collector.run_all_strategies(target_cheaters=1000)
    
    # Export results
    df = collector.export_cheaters("collected_cheaters.csv")
    
    print(f"\n✅ Collection complete!")
    print(f"   Total cheaters: {len(df)}")
    print(f"   Saved to: collected_cheaters.csv")
    print(f"\nNext steps:")
    print(f"   1. Run the enrichment script on collected_cheaters.csv")
    print(f"   2. Merge with your existing legitimate players")
    print(f"   3. Retrain with balanced dataset")


if __name__ == "__main__":
    main()