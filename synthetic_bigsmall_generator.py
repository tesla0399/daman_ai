#!/usr/bin/env python3
"""
High-Quality Synthetic Big/Small Data Generator
Generates synthetic sequences with >80% quality threshold based on discovered patterns
"""

import numpy as np
import pandas as pd
import json
import random
from collections import defaultdict, Counter
from typing import List, Dict, Tuple

class HighQualitySyntheticGenerator:
    def __init__(self, real_data_file='new_train.xlsx', patterns_file='bigsmall_patterns.json'):
        """
        Initialize generator with real data patterns
        
        Args:
            real_data_file: Path to real training data
            patterns_file: Path to discovered patterns JSON
        """
        self.real_data_file = real_data_file
        self.patterns_file = patterns_file
        self.real_sequences = []
        self.patterns = {}
        self.transition_probs = {}
        self.motifs = {}
        self.conditional_patterns = {}
        self.context_patterns = {}
        
        print("🎯 Initializing High-Quality Synthetic Generator...")
        self.load_real_data()
        self.load_patterns()
        self.analyze_real_data()
        
    def load_real_data(self):
        """Load real Big/Small sequences from Excel or CSV"""
        try:
            path = str(self.real_data_file)
            if path.lower().endswith('.csv'):
                df = pd.read_csv(path)
            else:
                df = pd.read_excel(path)

            # Accept common variants of the column name
            col_candidates = ['Big_Small', 'big_small', 'bigSmall', 'BigSmall', 'label']
            found_col = None
            for c in col_candidates:
                if c in df.columns:
                    found_col = c
                    break

            if found_col is not None:
                self.real_sequences = df[found_col].astype(str).tolist()
                print(f"✅ Loaded {len(self.real_sequences)} real sequences from {path}")
            else:
                print("❌ Expected Big_Small/label column not found in real data")
        except Exception as e:
            print(f"⚠️ Could not load real data: {e}")
    
    def load_patterns(self):
        """Load discovered patterns from JSON"""
        try:
            with open(self.patterns_file, 'r') as f:
                self.patterns = json.load(f)
            print(f"✅ Loaded patterns from {self.patterns_file}")
        except Exception as e:
            print(f"⚠️ Could not load patterns: {e}")
    
    def analyze_real_data(self):
        """Analyze real data to extract generation rules"""
        if not self.real_sequences:
            return
        
        print("📊 Analyzing real data patterns...")
        
        # 1. Transition probabilities
        self._compute_transition_probs()
        
        # 2. Extract frequent motifs
        self._extract_motifs()
        
        # 3. Conditional patterns
        self._compute_conditional_patterns()
        
        # 4. Context-aware patterns
        self._compute_context_patterns()
        
        print("✅ Real data analysis complete")
    
    def _compute_transition_probs(self):
        """Compute transition probabilities for different orders"""
        seq = self.real_sequences
        
        # Order 1: P(next | current)
        transitions_1 = defaultdict(lambda: defaultdict(int))
        for i in range(len(seq) - 1):
            transitions_1[seq[i]][seq[i+1]] += 1
        
        # Normalize to probabilities
        self.transition_probs[1] = {}
        for curr, nexts in transitions_1.items():
            total = sum(nexts.values())
            self.transition_probs[1][curr] = {next_val: count/total for next_val, count in nexts.items()}
        
        # Order 2: P(next | prev2, prev1)
        transitions_2 = defaultdict(lambda: defaultdict(int))
        for i in range(len(seq) - 2):
            context = (seq[i], seq[i+1])
            transitions_2[context][seq[i+2]] += 1
        
        self.transition_probs[2] = {}
        for context, nexts in transitions_2.items():
            total = sum(nexts.values())
            self.transition_probs[2][context] = {next_val: count/total for next_val, count in nexts.items()}
        
        # Order 3: P(next | prev3, prev2, prev1)
        transitions_3 = defaultdict(lambda: defaultdict(int))
        for i in range(len(seq) - 3):
            context = (seq[i], seq[i+1], seq[i+2])
            transitions_3[context][seq[i+3]] += 1
        
        self.transition_probs[3] = {}
        for context, nexts in transitions_3.items():
            total = sum(nexts.values())
            self.transition_probs[3][context] = {next_val: count/total for next_val, count in nexts.items()}
        
        print(f"  ✓ Computed transition probabilities (orders 1-3)")
    
    def _extract_motifs(self):
        """Extract frequent motifs of different lengths"""
        seq = self.real_sequences
        
        for k in [3, 4, 5, 6]:
            motif_counts = defaultdict(int)
            for i in range(len(seq) - k + 1):
                motif = tuple(seq[i:i+k])
                motif_counts[motif] += 1
            
            # Keep motifs with at least 1% support (more inclusive to avoid over-penalizing)
            min_support = max(2, int(0.01 * (len(seq) - k + 1)))
            self.motifs[k] = {motif: count for motif, count in motif_counts.items() 
                             if count >= min_support}
        
        print(f"  ✓ Extracted motifs (lengths 3-6)")
    
    def _compute_conditional_patterns(self):
        """Compute conditional pattern probabilities"""
        seq = self.real_sequences
        
        for pattern_len in [3, 4, 5]:
            conditional = defaultdict(lambda: defaultdict(int))
            
            for i in range(len(seq) - pattern_len * 2 + 1):
                curr_pattern = tuple(seq[i:i+pattern_len])
                next_pattern = tuple(seq[i+pattern_len:i+pattern_len*2])
                conditional[curr_pattern][next_pattern] += 1
            
            # Normalize
            self.conditional_patterns[pattern_len] = {}
            for curr_pat, next_pats in conditional.items():
                total = sum(next_pats.values())
                self.conditional_patterns[pattern_len][curr_pat] = {
                    next_pat: count/total for next_pat, count in next_pats.items()
                }
        
        print(f"  ✓ Computed conditional patterns")
    
    def _compute_context_patterns(self):
        """Compute context-aware patterns (what comes before/after)"""
        seq = self.real_sequences
        
        for pattern_len in [3, 4]:
            before_context = defaultdict(lambda: defaultdict(int))
            after_context = defaultdict(lambda: defaultdict(int))
            
            for i in range(len(seq) - pattern_len):
                pattern = tuple(seq[i:i+pattern_len])
                
                # What comes before (1 element)
                if i > 0:
                    before = seq[i-1]
                    before_context[pattern][before] += 1
                
                # What comes after (1 element)
                if i + pattern_len < len(seq):
                    after = seq[i+pattern_len]
                    after_context[pattern][after] += 1
            
            # Normalize
            self.context_patterns[pattern_len] = {'before': {}, 'after': {}}
            
            for pattern, befores in before_context.items():
                total = sum(befores.values())
                self.context_patterns[pattern_len]['before'][pattern] = {
                    b: count/total for b, count in befores.items()
                }
            
            for pattern, afters in after_context.items():
                total = sum(afters.values())
                self.context_patterns[pattern_len]['after'][pattern] = {
                    a: count/total for a, count in afters.items()
                }
        
        print(f"  ✓ Computed context patterns")
    
    def generate_sequence_markov(self, length=100, order=3, temperature=0.8):
        """
        Generate sequence using high-order Markov chains with temperature
        
        Args:
            length: Length of sequence to generate
            order: Markov order (1, 2, or 3)
            temperature: Sampling temperature (lower = more deterministic)
        """
        if order not in self.transition_probs:
            order = 1
        
        sequence = []
        
        # Initialize with a random real pattern
        if order == 1:
            sequence.append(random.choice(self.real_sequences[:100]))
        elif order == 2:
            start_idx = random.randint(0, len(self.real_sequences) - 2)
            sequence.extend(self.real_sequences[start_idx:start_idx+2])
        else:  # order == 3
            start_idx = random.randint(0, len(self.real_sequences) - 3)
            sequence.extend(self.real_sequences[start_idx:start_idx+3])
        
        # Generate rest of sequence
        while len(sequence) < length:
            if order == 1:
                context = sequence[-1]
            elif order == 2:
                context = tuple(sequence[-2:])
            else:  # order == 3
                context = tuple(sequence[-3:])
            
            # Get transition probabilities
            if context in self.transition_probs[order]:
                probs = self.transition_probs[order][context]
                
                # Apply temperature
                items = list(probs.keys())
                probs_array = np.array([probs[item] for item in items])
                probs_array = probs_array ** (1.0 / temperature)
                probs_array = probs_array / probs_array.sum()
                
                next_val = np.random.choice(items, p=probs_array)
                sequence.append(next_val)
            else:
                # Fallback: use order-1 or random
                if len(sequence) > 0 and sequence[-1] in self.transition_probs[1]:
                    probs = self.transition_probs[1][sequence[-1]]
                    next_val = np.random.choice(list(probs.keys()), 
                                               p=list(probs.values()))
                    sequence.append(next_val)
                else:
                    sequence.append(random.choice(['Big', 'Small']))
        
        return sequence[:length]
    
    def generate_sequence_motif_based(self, length=100, motif_length=4):
        """Generate sequence by stitching together frequent motifs"""
        if motif_length not in self.motifs or not self.motifs[motif_length]:
            return self.generate_sequence_markov(length)
        
        sequence = []
        motifs = list(self.motifs[motif_length].keys())
        weights = np.array([self.motifs[motif_length][m] for m in motifs])
        weights = weights / weights.sum()
        
        # Start with a random motif
        first_motif = motifs[np.random.choice(len(motifs), p=weights)]
        sequence.extend(list(first_motif))
        
        while len(sequence) < length:
            # Find motifs that overlap well with current ending
            current_end = tuple(sequence[-motif_length+1:])
            
            # Find motifs that start with current end
            matching_motifs = [m for m in motifs if m[:-1] == current_end]
            
            if matching_motifs:
                # Choose from matching motifs weighted by frequency
                match_weights = np.array([self.motifs[motif_length][m] for m in matching_motifs])
                match_weights = match_weights / match_weights.sum()
                chosen = matching_motifs[np.random.choice(len(matching_motifs), p=match_weights)]
                sequence.append(chosen[-1])
            else:
                # Fallback: choose any motif
                chosen = motifs[np.random.choice(len(motifs), p=weights)]
                sequence.extend(list(chosen))
        
        return sequence[:length]
    
    def generate_sequence_context_aware(self, length=100, pattern_length=3):
        """Generate sequence using context-aware patterns"""
        if pattern_length not in self.context_patterns:
            return self.generate_sequence_markov(length)
        
        sequence = []
        
        # Start with a random pattern
        patterns = list(self.context_patterns[pattern_length]['after'].keys())
        if not patterns:
            return self.generate_sequence_markov(length)
        
        start_pattern = random.choice(patterns)
        sequence.extend(list(start_pattern))
        
        while len(sequence) < length:
            current_pattern = tuple(sequence[-pattern_length:])
            
            # Look up what should come after this pattern
            if current_pattern in self.context_patterns[pattern_length]['after']:
                after_probs = self.context_patterns[pattern_length]['after'][current_pattern]
                items = list(after_probs.keys())
                probs = np.array([after_probs[item] for item in items])
                next_val = np.random.choice(items, p=probs)
                sequence.append(next_val)
            else:
                # Fallback to Markov
                if current_pattern in self.transition_probs.get(pattern_length, {}):
                    probs = self.transition_probs[pattern_length][current_pattern]
                    next_val = np.random.choice(list(probs.keys()), 
                                               p=list(probs.values()))
                    sequence.append(next_val)
                else:
                    sequence.append(random.choice(['Big', 'Small']))
        
        return sequence[:length]
    
    def generate_sequence_hybrid(self, length=100):
        """
        Generate high-quality sequence using hybrid approach
        Combines multiple generation strategies for >80% quality
        """
        # Use different strategies for different parts
        strategy = random.choice(['markov3', 'markov2', 'motif4', 'motif5', 'context3'])
        
        if strategy == 'markov3':
            return self.generate_sequence_markov(length, order=3, temperature=0.7)
        elif strategy == 'markov2':
            return self.generate_sequence_markov(length, order=2, temperature=0.8)
        elif strategy == 'motif4':
            return self.generate_sequence_motif_based(length, motif_length=4)
        elif strategy == 'motif5':
            return self.generate_sequence_motif_based(length, motif_length=5)
        else:  # context3
            return self.generate_sequence_context_aware(length, pattern_length=3)
    
    def calculate_quality_score(self, synthetic_seq):
        """
        Calculate quality score of synthetic sequence (0-1 scale)
        Quality based on similarity to real data patterns
        """
        if not self.real_sequences or not synthetic_seq:
            return 0.0
        
        scores = []
        
        # 1. Transition probability similarity
        syn_trans = self._get_transition_probs_from_seq(synthetic_seq)
        real_trans = self.transition_probs[1]
        trans_similarity = self._compare_distributions(syn_trans, real_trans)
        scores.append(trans_similarity)
        
        # 2. Motif coverage (window-based coverage vs frequent real motifs)
        motif_coverage = self._calculate_motif_coverage(synthetic_seq, motif_len=3)
        scores.append(motif_coverage)
        
        # 3. Run length distribution similarity
        run_similarity = self._compare_run_lengths(synthetic_seq)
        scores.append(run_similarity)
        
        # 4. Overall distribution (Big/Small ratio)
        dist_similarity = self._compare_distributions_simple(synthetic_seq)
        scores.append(dist_similarity)
        
        # Weighted average (slightly favor transitions and motifs)
        weights = [0.35, 0.35, 0.15, 0.15]
        quality = sum(s * w for s, w in zip(scores, weights))
        
        return quality
    
    def _get_transition_probs_from_seq(self, seq):
        """Get transition probabilities from a sequence"""
        trans = defaultdict(lambda: defaultdict(int))
        for i in range(len(seq) - 1):
            trans[seq[i]][seq[i+1]] += 1
        
        # Normalize
        result = {}
        for curr, nexts in trans.items():
            total = sum(nexts.values())
            result[curr] = {next_val: count/total for next_val, count in nexts.items()}
        
        return result
    
    def _compare_distributions(self, dist1, dist2):
        """Compare two conditional distributions via Jensen-Shannon similarity.
        For each context key, compute JS divergence over the categorical next-state distribution
        and convert to similarity as 1 - sqrt(JS).
        """
        if not dist1 or not dist2:
            return 0.0

        all_keys = set(dist1.keys()) | set(dist2.keys())
        similarities = []

        for key in all_keys:
            p = dist1.get(key)
            q = dist2.get(key)
            if p is None or q is None:
                continue

            # Union of outcomes
            outcomes = sorted(set(p.keys()) | set(q.keys()))
            if not outcomes:
                continue

            p_vec = np.array([p.get(o, 1e-6) for o in outcomes], dtype=float)
            q_vec = np.array([q.get(o, 1e-6) for o in outcomes], dtype=float)

            # Normalize to sum to 1 (guard against numerical issues)
            p_sum = p_vec.sum()
            q_sum = q_vec.sum()
            if p_sum == 0 or q_sum == 0:
                continue
            p_vec = p_vec / p_sum
            q_vec = q_vec / q_sum

            m = 0.5 * (p_vec + q_vec)
            # KL divergence with small epsilon to avoid log(0)
            eps = 1e-12
            kl_pm = np.sum(p_vec * np.log2((p_vec + eps) / (m + eps)))
            kl_qm = np.sum(q_vec * np.log2((q_vec + eps) / (m + eps)))
            js_div = 0.5 * (kl_pm + kl_qm)  # in [0, 1] for base-2 logs
            js_dist = np.sqrt(max(0.0, js_div))  # Jensen-Shannon distance
            similarity = max(0.0, 1.0 - js_dist)
            similarities.append(similarity)

        return float(np.mean(similarities)) if similarities else 0.5
    
    def _calculate_motif_coverage(self, synthetic_seq, motif_len=3):
        """Calculate what % of synthetic windows are among frequent real motifs.
        Uses window-based coverage to avoid penalizing diversity excessively.
        """
        if motif_len not in self.motifs:
            return 0.5

        real_motifs = set(self.motifs[motif_len].keys())
        if len(synthetic_seq) < motif_len:
            return 0.0

        total_windows = max(1, len(synthetic_seq) - motif_len + 1)
        hits = 0
        for i in range(total_windows):
            motif = tuple(synthetic_seq[i:i+motif_len])
            if motif in real_motifs:
                hits += 1

        coverage = hits / total_windows
        return coverage
    
    def _compare_run_lengths(self, synthetic_seq):
        """Compare run length distributions"""
        real_runs = self._get_run_lengths(self.real_sequences)
        syn_runs = self._get_run_lengths(synthetic_seq)
        
        if not real_runs or not syn_runs:
            return 0.5
        
        # Compare distributions
        real_avg = {k: np.mean(v) for k, v in real_runs.items()}
        syn_avg = {k: np.mean(v) for k, v in syn_runs.items()}
        
        similarities = []
        for key in ['Big', 'Small']:
            if key in real_avg and key in syn_avg:
                diff = abs(real_avg[key] - syn_avg[key])
                similarity = 1.0 / (1.0 + diff)
                similarities.append(similarity)
        
        return np.mean(similarities) if similarities else 0.5
    
    def _get_run_lengths(self, seq):
        """Get run lengths for Big and Small"""
        runs = {'Big': [], 'Small': []}
        if not seq:
            return runs
        
        current = seq[0]
        count = 1
        
        for val in seq[1:]:
            if val == current:
                count += 1
            else:
                runs[current].append(count)
                current = val
                count = 1
        runs[current].append(count)
        
        return runs
    
    def _compare_distributions_simple(self, synthetic_seq):
        """Compare simple Big/Small ratio with gentler scaling"""
        real_big_ratio = sum(1 for x in self.real_sequences if x == 'Big') / len(self.real_sequences)
        syn_big_ratio = sum(1 for x in synthetic_seq if x == 'Big') / len(synthetic_seq)

        diff = abs(real_big_ratio - syn_big_ratio)
        # Linearly penalize up to diff=0.5 -> similarity=0.0; scale factor 2
        similarity = max(0.0, 1.0 - diff * 2.0)

        return similarity
    
    def generate_high_quality_batch(self, num_sequences=100, length=100, min_quality=0.80):
        """
        Generate batch of high-quality sequences with quality threshold
        
        Args:
            num_sequences: Number of sequences to generate
            length: Length of each sequence
            min_quality: Minimum quality threshold (default 0.80)
        
        Returns:
            List of high-quality sequences
        """
        print(f"\n🚀 Generating {num_sequences} sequences with >{min_quality:.0%} quality threshold...")
        
        high_quality_sequences = []
        attempts = 0
        max_attempts = num_sequences * 5  # Try up to 5x
        
        quality_scores = []
        
        while len(high_quality_sequences) < num_sequences and attempts < max_attempts:
            # Generate sequence
            seq = self.generate_sequence_hybrid(length)
            
            # Calculate quality
            quality = self.calculate_quality_score(seq)
            quality_scores.append(quality)
            
            # Accept if quality meets threshold
            if quality >= min_quality:
                high_quality_sequences.append(seq)
                
                if len(high_quality_sequences) % 10 == 0:
                    avg_quality = np.mean(quality_scores[-10:])
                    print(f"  ✓ Generated {len(high_quality_sequences)}/{num_sequences} "
                          f"(Recent avg quality: {avg_quality:.1%})")
            
            attempts += 1
        
        if high_quality_sequences:
            final_avg_quality = np.mean([self.calculate_quality_score(seq) 
                                        for seq in high_quality_sequences])
            print(f"\n✅ Generated {len(high_quality_sequences)} sequences")
            print(f"   Average quality: {final_avg_quality:.1%}")
            print(f"   Attempts needed: {attempts}")
        else:
            print(f"\n⚠️ Could not generate sequences meeting quality threshold")
            print(f"   Best quality achieved: {max(quality_scores):.1%}")
        
        return high_quality_sequences
    
    def save_synthetic_data(self, sequences, output_file='synthetic_bigsmall_data.xlsx'):
        """Save synthetic sequences to Excel file"""
        df = pd.DataFrame({'Big_Small': [item for seq in sequences for item in seq]})
        df.to_excel(output_file, index=False)
        print(f"💾 Saved {len(df)} data points to {output_file}")


def main():
    """Main function to generate high-quality synthetic data"""
    print("="*80)
    print("HIGH-QUALITY SYNTHETIC BIG/SMALL DATA GENERATOR")
    print("="*80)
    
    # Initialize generator
    generator = HighQualitySyntheticGenerator(
        real_data_file='new_train.xlsx',
        patterns_file='bigsmall_patterns.json'
    )
    
    # Generate high-quality sequences
    sequences = generator.generate_high_quality_batch(
        num_sequences=100,
        length=100,
        min_quality=0.80
    )
    
    if sequences:
        # Save to file
        generator.save_synthetic_data(sequences, 'synthetic_bigsmall_high_quality.xlsx')
        
        # Show statistics
        print("\n📊 Synthetic Data Statistics:")
        all_values = [item for seq in sequences for item in seq]
        big_count = sum(1 for x in all_values if x == 'Big')
        small_count = len(all_values) - big_count
        print(f"   Total data points: {len(all_values)}")
        print(f"   Big: {big_count} ({big_count/len(all_values):.1%})")
        print(f"   Small: {small_count} ({small_count/len(all_values):.1%})")
        
        # Quality verification on sample
        print("\n🔍 Quality Verification (Sample):")
        for i in range(min(5, len(sequences))):
            quality = generator.calculate_quality_score(sequences[i])
            print(f"   Sequence {i+1}: Quality = {quality:.1%}")
    
    print("\n✅ Synthetic data generation complete!")


if __name__ == "__main__":
    main()
