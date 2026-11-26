def simple_verifier(query, answer, ground_truth=None):
    """Verify answer against ground truth. Handles numeric answers for GSM8K."""
    if ground_truth:
        # Try numeric comparison first (for GSM8K)
        try:
            import re
            # Extract numbers from both
            gt_nums = re.findall(r'-?\d+\.?\d*', str(ground_truth).replace(',', ''))
            ans_nums = re.findall(r'-?\d+\.?\d*', str(answer).replace(',', ''))
            
            if gt_nums and ans_nums:
                gt_val = float(gt_nums[-1])  # Take last number
                ans_val = float(ans_nums[-1])
                # Allow small floating point differences
                if abs(gt_val - ans_val) < 1e-6:
                    return 1.0
        except (ValueError, IndexError):
            pass
        
        # Fallback to string matching
        return 1.0 if ground_truth.lower().strip() in answer.lower() else 0.0
    
    # If no ground truth, use Jaccard similarity
    qset, aset = set(query.lower().split()), set(answer.lower().split())
    return len(qset & aset) / max(1, len(qset | aset))