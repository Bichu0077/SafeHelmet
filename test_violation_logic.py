"""
Quick test to verify that machinery is NOT counted as a violation
"""

# Test the violation logic
safety_violations = ['NO-Hardhat', 'NO-Mask', 'NO-Safety Vest']
safety_equipment = ['Hardhat', 'Mask', 'Safety Vest', 'helmet', 'safety-suit']

test_detections = [
    'Hardhat',
    'machinery',
    'NO-Hardhat', 
    'Person',
    'vehicle',
    'NO-Mask',
    'tools',
    'Safety Vest'
]

print("🧪 Testing Violation Logic")
print("=" * 30)

for detection in test_detections:
    is_violation = detection in safety_violations
    is_safety_equipment = detection in safety_equipment
    
    if is_violation:
        status = "🚨 VIOLATION"
        color = "RED"
    elif is_safety_equipment:
        status = "✅ SAFE EQUIPMENT"
        color = "GREEN"
    else:
        status = "📦 NEUTRAL"
        color = "CYAN"
    
    print(f"{detection:20} -> {status} ({color})")

print("\n" + "=" * 30)
print("SUMMARY:")
print(f"Violations: {[d for d in test_detections if d in safety_violations]}")
print(f"Safe Equipment: {[d for d in test_detections if d in safety_equipment]}")
print(f"Neutral: {[d for d in test_detections if d not in safety_violations and d not in safety_equipment]}")

# Test safety assessment
violations_detected = [d for d in test_detections if d in safety_violations]
is_safe = len(violations_detected) == 0

print(f"\n🔍 SAFETY ASSESSMENT:")
print(f"Violations found: {violations_detected}")
print(f"Overall status: {'✅ SAFE' if is_safe else '🚨 UNSAFE'}")
print(f"Reason: {'No violations detected' if is_safe else 'Violations detected - immediate action required'}")