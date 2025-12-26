"""
mixtures.py

Defines a registry of dataset mixtures and weights for the Open-X Embodiment Datasets. Each dataset is associated with
a float "sampling weight"

Extended to support per-dataset data_root_dir for flexible multi-source training.
"""

from typing import Dict, List, Tuple, Optional


# Dataset mixture name mapped to a list of tuples containing:
## {nakename: [(data_name, sampling_weight, robot_type)] }
DATASET_NAMED_MIXTURES = {

    "custom_dataset": [
        ("custom_dataset_name", 1.0, "custom_robot_config"),
    ],
    "custom_dataset_2": [
        ("custom_dataset_name_1", 1.0, "custom_robot_config"),
        ("custom_dataset_name_2", 1.0, "custom_robot_config"),
    ],

    "libero_all": [
        ("libero_object_no_noops_1.0.0_lerobot", 1.0, "libero_franka"),
        ("libero_goal_no_noops_1.0.0_lerobot", 1.0, "libero_franka"),
        ("libero_spatial_no_noops_1.0.0_lerobot", 1.0, "libero_franka"),
        ("libero_10_no_noops_1.0.0_lerobot", 1.0, "libero_franka"),
                # ("libero_90_no_noops_lerobot", 1.0, "libero_franka"),
    ],
    "bridge": [
        ("bridge_orig_1.0.0_lerobot", 1.0, "oxe_bridge"),
    ],
    "bridge_rt_1": [
        ("bridge_orig_1.0.0_lerobot", 1.0, "oxe_bridge"),
        ("fractal20220817_data_0.1.0_lerobot", 1.0, "oxe_rt1"),
    ],

    "demo_sim_pick_place": [
        ("sim_pick_place", 1.0, "demo_sim_franka_delta_joints"),
    ],

    "custom_dataset": [
        ("custom_dataset_name", 1.0, "custom_robot_config"),
    ],
    "custom_dataset_2": [
        ("custom_dataset_name_1", 1.0, "custom_robot_config"),
        ("custom_dataset_name_2", 1.0, "custom_robot_config"),
    ],

    "fourier_gr1_unified_1000": [
        ("gr1_unified.PnPBottleToCabinetClose_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PnPCanToDrawerClose_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PnPCupToDrawerClose_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PnPMilkToMicrowaveClose_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PnPPotatoToMicrowaveClose_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PnPWineToCabinetClose_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PosttrainPnPNovelFromCuttingboardToBasketSplitA_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PosttrainPnPNovelFromCuttingboardToCardboardboxSplitA_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PosttrainPnPNovelFromCuttingboardToPanSplitA_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PosttrainPnPNovelFromCuttingboardToPotSplitA_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PosttrainPnPNovelFromCuttingboardToTieredbasketSplitA_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PosttrainPnPNovelFromPlacematToBasketSplitA_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PosttrainPnPNovelFromPlacematToBowlSplitA_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PosttrainPnPNovelFromPlacematToPlateSplitA_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PosttrainPnPNovelFromPlacematToTieredshelfSplitA_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PosttrainPnPNovelFromPlateToBowlSplitA_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PosttrainPnPNovelFromPlateToCardboardboxSplitA_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PosttrainPnPNovelFromPlateToPanSplitA_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PosttrainPnPNovelFromPlateToPlateSplitA_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PosttrainPnPNovelFromTrayToCardboardboxSplitA_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PosttrainPnPNovelFromTrayToPlateSplitA_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PosttrainPnPNovelFromTrayToPotSplitA_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PosttrainPnPNovelFromTrayToTieredbasketSplitA_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PosttrainPnPNovelFromTrayToTieredshelfSplitA_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
    ],

    "BEHAVIOR_challenge": [
        ("behavior-1k", 1.0, "R1Pro", "/robot_data"),
    ],

    # ============================================================================
    # Mixed datasets: Galaxea + Behavior-1k
    # ============================================================================
    "galaxea_behavior_mix": [
        # Galaxea datasets (you can add more as needed)
        ("Adjust_The_Air_Conditioner_Temperature_20250711_006", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Arrange_Fruits_20250819_011", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Arrange_The_Fruits_20250716_006", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Clean_The_Sink_20250710_006", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Pour_Water_20250801_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        # Behavior-1k (all 50 tasks)
        ("behavior-1k", 1.0, "R1Pro", "/robot_data"),
    ],
    
    # Smaller version for testing
    "galaxea_behavior_test": [
        # One galaxea task
        ("Adjust_The_Air_Conditioner_Temperature_20250711_006", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        # Behavior-1k (can use task_id filter in yaml to select specific tasks)
        ("behavior-1k", 1.0, "R1Pro", "/robot_data"),
    ],


    "SO101_pick": [
        ("pick_dataset_name", 1.0, "SO101"),
    ],

    "arx_x5": [
        ("arx_x5", 1.0, "arx_x5"),
    ],

    "robotwin": [
        ("adjust_bottle", 1.0, "robotwin"),
        ("beat_block_hammer", 1.0, "robotwin"),
        ("blocks_ranking_rgb", 1.0, "robotwin"),
        ("blocks_ranking_size", 1.0, "robotwin"),
        ("click_alarmclock", 1.0, "robotwin"),
        ("click_bell", 1.0, "robotwin"),
        ("dump_bin_bigbin", 1.0, "robotwin"),
        ("grab_roller", 1.0, "robotwin"),
        ("handover_block", 1.0, "robotwin"),
        ("handover_mic", 1.0, "robotwin"),
        ("hanging_mug", 1.0, "robotwin"),
        ("lift_pot", 1.0, "robotwin"),
        ("move_can_pot", 1.0, "robotwin"),
        ("move_pillbottle_pad", 1.0, "robotwin"),
        ("move_playingcard_away", 1.0, "robotwin"),
        ("move_stapler_pad", 1.0, "robotwin"),
        ("open_laptop", 1.0, "robotwin"),
        ("open_microwave", 1.0, "robotwin"),
        ("pick_diverse_bottles", 1.0, "robotwin"),
        ("pick_dual_bottles", 1.0, "robotwin"),
        ("place_a2b_left", 1.0, "robotwin"),
        ("place_a2b_right", 1.0, "robotwin"),
        ("place_bread_basket", 1.0, "robotwin"),
        ("place_bread_skillet", 1.0, "robotwin"),
        ("place_burger_fries", 1.0, "robotwin"),
        ("place_can_basket", 1.0, "robotwin"),
        ("place_cans_plasticbox", 1.0, "robotwin"),
        ("place_container_plate", 1.0, "robotwin"),
        ("place_dual_shoes", 1.0, "robotwin"),
        ("place_empty_cup", 1.0, "robotwin"),
        ("place_fan", 1.0, "robotwin"),
        ("place_mouse_pad", 1.0, "robotwin"),
        ("place_object_basket", 1.0, "robotwin"),
        ("place_object_scale", 1.0, "robotwin"),
        ("place_object_stand", 1.0, "robotwin"),
        ("place_phone_stand", 1.0, "robotwin"),
        ("place_shoe", 1.0, "robotwin"),
        ("press_stapler", 1.0, "robotwin"),
        ("put_bottles_dustbin", 1.0, "robotwin"),
        ("put_object_cabinet", 1.0, "robotwin"),
        ("rotate_qrcode", 1.0, "robotwin"),
        ("scan_object", 1.0, "robotwin"),
        ("shake_bottle", 1.0, "robotwin"),
        ("shake_bottle_horizontally", 1.0, "robotwin"),
        ("stack_blocks_three", 1.0, "robotwin"),
        ("stack_blocks_two", 1.0, "robotwin"),
        ("stack_bowls_three", 1.0, "robotwin"),
        ("stack_bowls_two", 1.0, "robotwin"),
        ("stamp_seal", 1.0, "robotwin"),
        ("turn_switch", 1.0, "robotwin"),
    ],

    "robotwin_task1": [
        ("adjust_bottle", 1.0, "robotwin"),
    ],
    "robotwin_task2": [
        ("place_a2b_left", 1.0, "robotwin"),
        ("place_a2b_right", 1.0, "robotwin"),
    ],

    # Galaxea R1 Lite - All datasets with unified 80-dim action space
    "galaxea_with_a2d": [
        ("Adjust_The_Air_Conditioner_Temperature_20250711_006", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Arrange_Fruits_20250819_011", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Arrange_Mineral_Water_Bottles_On_The_Desk_20250721_008", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Arrange_Sofa_Cushions_20250708_006", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Arrange_Sofa_Cushions_20250804_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Arrange_The_Fruits_20250716_006", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Arrange_The_Fruits_20250731_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Arrange_The_Fruits_20250822_013", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Arrange_The_Sofa_Cushions_20250722_008", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Arrange_The_Tray_20250725_010", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Arrange_The_Tray_20250804_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Arrange_The_Tray_20250822_013", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Arrange_Throw_Pillows_On_Living_Room_Sofa_20250624_002", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Arrange_Toiletries_20250731_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Bedside_Console_With_Switch_Panel20250624_002", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Boil_The_Water_20250714_006", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Boil_The_Water_20250801_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Chair_Push_And_Place_20250709_006", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Chair_Push_And_Place_20250719_008", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Chair_Push_And_Place_20250801_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Check_Out_At_Self-checkout_Counter_20250607_003", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Clean_Cutting_Board_20250627_002", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Clean_The_Chopping_Board_20250722_008", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Clean_The_Cutting_Board_20250711_006", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Clean_The_Cutting_Board_20250804_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Clean_The_Mirror_20250714_006", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Clean_The_Mirror_20250731_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Clean_The_Sink_20250710_006", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Clean_The_Sink_20250721_008", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Clean_The_Sink_20250730_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Clean_The_Sofa20250627_002", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Clean_The_Toilet20250618_001", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Clean_Toilet_20250625_002", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Clothes_Into_The_Basket_20250728_010", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Collect_Juice_20250621_001", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Connect_Router_Cables_20250625_002", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Cooking_Food_In_An_Air_Fryer_20250719_008", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Cooking_Food_In_An_Air_Fryer_20250801_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Desktop_Garbage_Decluttering_20250712_006", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Desktop_Garbage_Organizing20250721_008", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Desktop_Trash_Disposal_20250729_011", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Dispose_Of_Garbage_In_The_Trash_Can", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Dispose_Of_Leftover_Food_20250626_002", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Doll_Storage_20250731_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Dry_Clothes_In_A_Dryer_20250619_001", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Egg_Placement20250703_002", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Enter_Exit_Door_Turn_On_Off_lights_20250620_001", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Floor_cloth_wiping_stains_20250614_001", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Flowers_Are_Inserted_Into_Vases_20250725_010", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Fold_Clothes20250617_001", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Fold_Clothes_20250807_011", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("From_Kitchen_To_Bedroom20250703_002", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Handle_Plates_20250619_001", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Handle_The_Wooden_Barrel_Lid20250619_001", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Hang_Clothes20250625_002", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Hang_The_Towel_On_The_Shelf_20250715_006", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Hang_The_Towel_On_The_Shelf_20250722_008", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Hang_The_Towel_On_The_Shelf_20250805_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Heat_Food_In_Microwave_Oven_20250703_003", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Heat_Food_In_The_Microwave_20250710_006", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Insert_Flowers_Into_A_Vase_20250711_006", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Iron_The_Clothes_20250728_010", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Layered_Shoe_Cabinet_For_Placing_Slippers_20250728_010", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Lift_The_Steamer_Lid20250618_001", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Lift_up_the_carpet_and_wipe_the_floor_20250625_002", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Locker_torage_And_Retrieval20250623_002", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Make_Breakfast_20250626_002", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Make_Breakfast_20250726_010", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Make_Milk_Powder_20250728_010", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Make_Milk_Powder_20250731_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Make_Tea_20250624_002", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Make_The_Bed_20250616_001", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Make_The_Bed_20250708_006", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Make_The_Bed_20250730_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Milk_Powder_Preparation20250701_002", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Open_And_Close_Curtains_20250708_006", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Open_And_Close_Microwave_Oven_20250623_002", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Open_And_Close_Nightstand_Door_20250625_002", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Open_And_Close_Nightstand_Drawer_20250624_002", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Open_And_Close_The_Curtain_20250728_010", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Open_And_Close_The_Curtain_20250804_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Open_And_Close_The_Door_20250802_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Open_And_Close_The_Nightstand_To_Place_Items_20250802_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Open_And_Close_The_Notebook20250628_002", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Open_And_Close_The_Refrigerator_Drawer_To_Place_Items_20250728_010", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Open_And_Close_The_Refrigerator_Drawer_To_Place_Items_20250802_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Open_Close_Lid_Stirring_20250618_001", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Open_Or_Close_The_Cabinet_Door_To_Place_Items_20250719_008", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Open_Or_Close_The_Cabinet_Door_To_Place_Items_20250801_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Open_The_Bedroom_Door_To_Enter20250701_002", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Open_and_close_the_freezer_door_20250620", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Opening_Or_Closing_Refrigerator_Drawers_To_Store_And_Retrieve_Items20250624_002", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Organize_Dried_Fruit_And_Meat_Shelves_20250702_003", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Organize_Mineral_Water_Bottles_0n_The_Table_20250709_006", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Organize_Potato_Chip_Shelves_20250701_003", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Organize_Refrigerated_Beverage_Case_20250704_003", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Organize_Refrigerated_shelf_20250703_003", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Organize_Refrigerator_Items0250703_002", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Organize_The_Beverage_Cooler_20250630_003", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Organize_The_Bread_Shelf_20250630_003", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Organize_The_Coat_Rack20250617_001", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Organize_The_Condiment_Shelf_20250731_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Organize_The_Potato_Chip_Shelf_20250630_003", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Organize_The_Seasoning_Shelf_20250620_001", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Organize_The_Seasoning_Shelf_20250717_006", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Organize_The_Signs20250618_001", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Organize_The_Toiletries_20250719_008", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Organize_The_Wall-mounted_Coat_Rack_20250716_006", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Organize_Toys_20250628_002", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Organize_Toys_20250716_006", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Organize_trays_20250621_001", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Organizing_Desktop_Trash_20250630_003", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Pack_Medicines_Into_Medicine_Box_20250707_005", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Pen_Case_For_Storing_Stationery_20250717_006", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Pen_Case_For_Storing_Stationery_20250719_008", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Pen_Case_For_Storing_Stationery_20250802_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Pick_And_Place_Items_On_The_Bread_Shelf_20250701_003", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Pick_And_Place_Items_On_The_Potato_Chip_Shelves_20250701_003", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Pick_And_place_Ice_Cream_Freezer", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Pick_Up_Garbage_On_The_Ground_20250724_010", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Pick_Up_Garbage_On_The_Ground_20250801_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Pick_Up_Garbage_On_The_Ground_20250805_011", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Pick_Up_Or_Put_Down_The_Clip20250619", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Pick_Up_Trash_From_Ground_20250709_006", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Place_Slippers_In_The_Layered_Shoe_Cabinet_20250805_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Place_The_Dress_Shirt_On_The_Hanger20250619_001", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Plug_And_Unplug_Switch_Lights_20250726_010", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Plug_And_Unplug_Switch_Lights_20250802_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Plug_Into_A_Fixed_Socket_20250710_006", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Plug_Into_A_Fixed_Socket_20250722_008", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Plug_The_Socket_20250616_001", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("PourWater_20250614", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Pour_Leftovers_20250802_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Pour_Out_The_Leftover_Food_20250714_006", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Pour_The_Leftover_Food_20250724_010", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Pour_Water20250708_006", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Pour_Water_20250801_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Pour_Water_20250806_011", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Pull_Out_The_Cap_20250725_010", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Push_And_Pull_The_Chair_20250728_010", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Push_In_Chairs_20250614_001", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Pushing_Garbage_Trucks_To_Put_Garbage_Away20250707_005", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Put_A_Bag_In_The_Trash_Can20250617_001", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Put_Clothes_Into_The_Basket_20250709_006", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Put_Clothes_Into_The_Basket_20250731_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Put_Clothes_Into_The_Basket_20250813_011", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Put_Clothes_Into_Wardrobe_20250707_005", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Put_Shoes_Into_The_Shoe_Box_20250801_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Put_Slippers_Into_Floor_Standing_Shoe_Cabinet_20250620_001", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Put_The_Flowers_In_The_Vase20250618_001", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Put_The_Glasses_In_The_Glasses_Case_20250722_008", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Put_The_Glasses_In_The_Glasses_Case_20250731_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Put_The_Items_Into_The_Storage_Box_20250929_002_007", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Put_The_Landline_Phone_Back_In_Place_20250725_010", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Put_The_Pen_Into_The_Pen_Holder_20250722_008", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Put_The_Pen_Into_The_Pen_Holder_20250724_010", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Put_The_Pen_Into_The_Pen_Holder_20250731_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Put_The_Phone_Back_In_place_20250716_006", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Put_The_Pillow_On_The_Bed20250617_001", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Put_The_Shoes_Into_The_Shoe_Box_202507116_006", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Put_The_Shoes_Into_The_Shoebox_20250725_010", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Put_The_Trash_Bag_At_The_Door20250626_002", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Put_the_shoes_into_the_shoe_box_20250621_001", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("ReplaceFacialTissue_20250613_001", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Replace_The_Toilet_Paper_Roll_20250712_006", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Replace_The_Toilet_Paper_Roll_20250805_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Replace_The_Toiletries_20250616_001", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Replace_Toilet_Paper_20250623_002", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Retrieving_And_Placing_Items_Inside_The_TV_Cabinet_20250726_010", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Retrieving_And_Placing_Items_Inside_The_TV_Cabinet_20250805_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("ReturnClothesToBasket_20250613_001", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Ring_The_Landline20250627_002", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Serve_Soup_In_The_Rice_Pot_20250717_006", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Serve_Soup_With_A_Rice_Pot_20250801_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Sliding_Bar_Stool_20250625_002", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Sort_Out_Desktop_Garbage20250802_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Steam_Rice_20250711_006", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Steam_Rice_20250721_008", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Steam_Rice_20250729_010", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Steam_Rice_20250730_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Stir-Fry_Dishes_20250726_010", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Stir-fry_20250722_008", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Stir-frying_20250627_002", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Storage_Tools_20250722_008", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Storage_Tools_20250725_010", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Storage_Tools_20250802_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Storage_Towels_20250715_006", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Storage_Towels_20250721_008", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Store_Dolls_20250812_011", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Store_Fruit_20250811_011", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Store_Tableware_20250625_002", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Store_The_Dolls_20250719_008", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Switch_The_Fan_On_And_Off_20250725_010", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Switch_The_Fan_On_And_Off_20250804_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Switch_The_Rotating_Nightstand_And_Place_Items_20250804_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Switch_The_Sign_20250616_001", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Take_A_Drink_Out_Of_Fridge_And_Put_It_On_Table_20250712_006", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Take_And_Place_The_Portable_Power_Bank20250628_002", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Take_And_Put_Items_In_And_Out_Of_The_Microwave_Oven_20250731_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Take_Drinks_From_The_Refrigerator_And_Place_Them_On_The_Table_20250728_010", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Take_Out_The_Laundry_From_The_Washing_Machine20250618_001", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Take_a_bowl_from_the_cabinet_20250620_001", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Take_and_place_tableware_20250620_001", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Taking_And_Placing_Shoes_In_The_Shoe_Cabinet20250624_002", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Tidy_Up_Bathroom_Toiletries_20250623_002", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Toast_Bread_20250618_001", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Turn_0n_The_Food_Pot20250618_001", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Turn_On_And_Off_Central_Air_Conditioning_System_20250623_002", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Turn_On_And_Off_Central_Air_Conditioning_System_20250624_002_special", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Turn_On_And_Off_The_Air_Conditioner_20250802_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Turn_On_And_Off_The_Small_Fan_20250711_006", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Turn_On_And_Turn_Off_The_Air_Conditioner_20250724_010", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Turn_On_Off_The_Light_20250619_001", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Twist_The_Bottle_Cap20250619_001", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Twist_The_Bottle_Cap_20250725_010", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Twist_The_Bottle_Cap_20250731_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Uncap_The_Pen_20250804_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Use_Of_Objects_20250704_003", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Use_The_Drawer_To_Store_The_Hair_Dryer20250625_002", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Washing_Machine_Washes_Clothes_20250728_010", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Water_Dispenser_Connected_To_Water20250707_005", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Wearing_A_Strip_Rack_Hanging_Clothes_For_Retrieval_20250724_010", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Wipe_The_Desktop_20250801_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Wipe_The_Desktop_20250804_011", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Wipe_The_Sewage_Stains_With_A_Ground_Cloth_20250709_006", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Wipe_The_Sewage_Stains_With_A_Ground_Cloth_20250725_010", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("Wipe_The_Sewage_Stains_With_A_Ground_Cloth_20250801_012", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        ("agibotworld/task_352", 1.0, "agibot_a2d", "/data/data/robot_data/agibot/AgiBotWorld-Alpha/lerobot"),
        ("agibotworld/task_354", 1.0, "agibot_a2d", "/data/data/robot_data/agibot/AgiBotWorld-Alpha/lerobot"),
        ("agibotworld/task_356", 1.0, "agibot_a2d", "/data/data/robot_data/agibot/AgiBotWorld-Alpha/lerobot"),
        ("agibotworld/task_357", 1.0, "agibot_a2d", "/data/data/robot_data/agibot/AgiBotWorld-Alpha/lerobot"),
        ("agibotworld/task_358", 1.0, "agibot_a2d", "/data/data/robot_data/agibot/AgiBotWorld-Alpha/lerobot"),
        ("agibotworld/task_359", 1.0, "agibot_a2d", "/data/data/robot_data/agibot/AgiBotWorld-Alpha/lerobot"),
        ("agibotworld/task_360", 1.0, "agibot_a2d", "/data/data/robot_data/agibot/AgiBotWorld-Alpha/lerobot"),
        ("agibotworld/task_361", 1.0, "agibot_a2d", "/data/data/robot_data/agibot/AgiBotWorld-Alpha/lerobot"),
        ("agibotworld/task_362", 1.0, "agibot_a2d", "/data/data/robot_data/agibot/AgiBotWorld-Alpha/lerobot"),
        ("agibotworld/task_365", 1.0, "agibot_a2d", "/data/data/robot_data/agibot/AgiBotWorld-Alpha/lerobot"),
        ("agibotworld/task_366", 1.0, "agibot_a2d", "/data/data/robot_data/agibot/AgiBotWorld-Alpha/lerobot"),
        ("agibotworld/task_367", 1.0, "agibot_a2d", "/data/data/robot_data/agibot/AgiBotWorld-Alpha/lerobot"),
        ("agibotworld/task_368", 1.0, "agibot_a2d", "/data/data/robot_data/agibot/AgiBotWorld-Alpha/lerobot"),
        ("agibotworld/task_372", 1.0, "agibot_a2d", "/data/data/robot_data/agibot/AgiBotWorld-Alpha/lerobot"),
        ("agibotworld/task_374", 1.0, "agibot_a2d", "/data/data/robot_data/agibot/AgiBotWorld-Alpha/lerobot"),
        ("agibotworld/task_375", 1.0, "agibot_a2d", "/data/data/robot_data/agibot/AgiBotWorld-Alpha/lerobot"),
        ("agibotworld/task_376", 1.0, "agibot_a2d", "/data/data/robot_data/agibot/AgiBotWorld-Alpha/lerobot"),
        ("agibotworld/task_377", 1.0, "agibot_a2d", "/data/data/robot_data/agibot/AgiBotWorld-Alpha/lerobot"),
        ("agibotworld/task_378", 1.0, "agibot_a2d", "/data/data/robot_data/agibot/AgiBotWorld-Alpha/lerobot"),
        ("agibotworld/task_380", 1.0, "agibot_a2d", "/data/data/robot_data/agibot/AgiBotWorld-Alpha/lerobot"),
        ("agibotworld/task_384", 1.0, "agibot_a2d", "/data/data/robot_data/agibot/AgiBotWorld-Alpha/lerobot"),
        ("agibotworld/task_385", 1.0, "agibot_a2d", "/data/data/robot_data/agibot/AgiBotWorld-Alpha/lerobot"),
        ("agibotworld/task_388", 1.0, "agibot_a2d", "/data/data/robot_data/agibot/AgiBotWorld-Alpha/lerobot"),
        ("agibotworld/task_389", 1.0, "agibot_a2d", "/data/data/robot_data/agibot/AgiBotWorld-Alpha/lerobot"),
        ("agibotworld/task_390", 1.0, "agibot_a2d", "/data/data/robot_data/agibot/AgiBotWorld-Alpha/lerobot"),
        ("agibotworld/task_392", 1.0, "agibot_a2d", "/data/data/robot_data/agibot/AgiBotWorld-Alpha/lerobot"),
        ("agibotworld/task_398", 1.0, "agibot_a2d", "/data/data/robot_data/agibot/AgiBotWorld-Alpha/lerobot"),
        ("agibotworld/task_410", 1.0, "agibot_a2d", "/data/data/robot_data/agibot/AgiBotWorld-Alpha/lerobot"),
        ("agibotworld/task_414", 1.0, "agibot_a2d", "/data/data/robot_data/agibot/AgiBotWorld-Alpha/lerobot"),
        ("agibotworld/task_421", 1.0, "agibot_a2d", "/data/data/robot_data/agibot/AgiBotWorld-Alpha/lerobot"),
        ("agibotworld/task_422", 1.0, "agibot_a2d", "/data/data/robot_data/agibot/AgiBotWorld-Alpha/lerobot"),
        ("agibotworld/task_424", 1.0, "agibot_a2d", "/data/data/robot_data/agibot/AgiBotWorld-Alpha/lerobot"),
        ("agibotworld/task_440", 1.0, "agibot_a2d", "/data/data/robot_data/agibot/AgiBotWorld-Alpha/lerobot"),
        ("agibotworld/task_446", 1.0, "agibot_a2d", "/data/data/robot_data/agibot/AgiBotWorld-Alpha/lerobot"),
    ],
    "unified_galaxea_agibot_test": [
        # Galaxea datasets (first 50 for example, you can add more)
        ("Adjust_The_Air_Conditioner_Temperature_20250711_006", 1.0, "galaxea_r1_lite_computed_ee", "/data/lh/data/galaxea"),
        # AgiBot datasets
        ("agibotworld/task_352", 1.0, "agibot_a2d", "/data/data/robot_data/agibot/AgiBotWorld-Alpha/lerobot"),
    ],

}

# ============================================================================
# Convenience aliases for common dataset combinations
# ============================================================================

# galaxea_all: Only Galaxea R1 Lite datasets (without AgiBot)
# Extract only galaxea datasets from galaxea_with_a2d
DATASET_NAMED_MIXTURES["galaxea_all"] = [
    item for item in DATASET_NAMED_MIXTURES["galaxea_with_a2d"]
    if "galaxea_r1_lite_computed_ee" in item[2]
]

# agibot_all: Only AgiBot A2D datasets
DATASET_NAMED_MIXTURES["agibot_all"] = [
    item for item in DATASET_NAMED_MIXTURES["galaxea_with_a2d"]
    if "agibot_a2d" in item[2]
]

def parse_mixture_spec(mixture_spec: List) -> List[Tuple[str, float, str, Optional[str]]]:
    """
    Parse mixture specification to ensure backward compatibility.
    
    Handles both old format (3 elements) and new format (4 elements with data_root).
    
    Args:
        mixture_spec: List of tuples, either (name, weight, robot_type) or (name, weight, robot_type, data_root)
    
    Returns:
        List of tuples in (name, weight, robot_type, data_root) format
    """
    parsed = []
    for item in mixture_spec:
        if len(item) == 3:
            # Old format: (name, weight, robot_type)
            parsed.append((item[0], item[1], item[2], None))
        elif len(item) == 4:
            # New format: (name, weight, robot_type, data_root)
            parsed.append(item)
        else:
            raise ValueError(f"Invalid mixture spec item: {item}")
    return parsed
