"""مولّد تلقائياً — مكتبة deel_torchlip لـ APL.

مكتبة deel للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية deel، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

DEEL_TORCHLIP_FUNCS = {
    "ديل_تورتشليب_فونكتيونال_أقصى_أدنى": "deel.torchlip.functional.max_min",
    "ديل_تورتشليب_فونكتيونال_ابلي_ريدوكتيون": "deel.torchlip.functional.apply_reduction",
    "ديل_تورتشليب_فونكتيونال_بروسيس_لابيلس_فور_مولتي_جبو": "deel.torchlip.functional.process_labels_for_multi_gpu",
    "ديل_تورتشليب_فونكتيونال_جمّع_رتّب": "deel.torchlip.functional.group_sort",
    "ديل_تورتشليب_فونكتيونال_جمّع_رتّب_2": "deel.torchlip.functional.group_sort_2",
    "ديل_تورتشليب_فونكتيونال_فول_رتّب": "deel.torchlip.functional.full_sort",
    "ديل_تورتشليب_فونكتيونال_كر_لوس": "deel.torchlip.functional.kr_loss",
    "ديل_تورتشليب_فونكتيونال_كر_لوس_ستاندارد": "deel.torchlip.functional.kr_loss_standard",
    "ديل_تورتشليب_فونكتيونال_كر_لوس_مولتي_جبو": "deel.torchlip.functional.kr_loss_multi_gpu",
    "ديل_تورتشليب_فونكتيونال_ليبستشيتز_بريلو": "deel.torchlip.functional.lipschitz_prelu",
    "ديل_تورتشليب_فونكتيونال_متماثل_حشو": "deel.torchlip.functional.SymmetricPad",
    "ديل_تورتشليب_فونكتيونال_متماثل_حشو_فوروارد": "deel.torchlip.functional.SymmetricPad.forward",
    "ديل_تورتشليب_فونكتيونال_نيج_كر_لوس": "deel.torchlip.functional.neg_kr_loss",
    "ديل_تورتشليب_فونكتيونال_هكر_لوس": "deel.torchlip.functional.hkr_loss",
    "ديل_تورتشليب_فونكتيونال_هكر_مولتيكلاس_لوس": "deel.torchlip.functional.hkr_multiclass_loss",
    "ديل_تورتشليب_فونكتيونال_هينج_مارجين_لوس": "deel.torchlip.functional.hinge_margin_loss",
    "ديل_تورتشليب_فونكتيونال_هينج_مولتيكلاس_لوس": "deel.torchlip.functional.hinge_multiclass_loss",
    "ديل_تورتشليب_مودوليس_اكتيفاتيون_LP_ري_LU": "deel.torchlip.modules.activation.LPReLU",
    "ديل_تورتشليب_مودوليس_اكتيفاتيون_LP_ري_LU_فانيلا_يكسبورت": "deel.torchlip.modules.activation.LPReLU.vanilla_export",
    "ديل_تورتشليب_مودوليس_اكتيفاتيون_LP_ري_LU_فوروارد": "deel.torchlip.modules.activation.LPReLU.forward",
    "ديل_تورتشليب_مودوليس_اكتيفاتيون_أقصى_أدنى": "deel.torchlip.modules.activation.MaxMin",
    "ديل_تورتشليب_مودوليس_اكتيفاتيون_أقصى_أدنى_فانيلا_يكسبورت": "deel.torchlip.modules.activation.MaxMin.vanilla_export",
    "ديل_تورتشليب_مودوليس_اكتيفاتيون_أقصى_أدنى_فوروارد": "deel.torchlip.modules.activation.MaxMin.forward",
    "ديل_تورتشليب_مودوليس_اكتيفاتيون_جمّع_رتّب": "deel.torchlip.modules.activation.GroupSort",
    "ديل_تورتشليب_مودوليس_اكتيفاتيون_جمّع_رتّب_2": "deel.torchlip.modules.activation.GroupSort2",
    "ديل_تورتشليب_مودوليس_اكتيفاتيون_جمّع_رتّب_فانيلا_يكسبورت": "deel.torchlip.modules.activation.GroupSort.vanilla_export",
    "ديل_تورتشليب_مودوليس_اكتيفاتيون_جمّع_رتّب_فوروارد": "deel.torchlip.modules.activation.GroupSort.forward",
    "ديل_تورتشليب_مودوليس_اكتيفاتيون_فول_رتّب": "deel.torchlip.modules.activation.FullSort",
    "ديل_تورتشليب_مودوليس_اكتيفاتيون_هاوس_هولدير": "deel.torchlip.modules.activation.HouseHolder",
    "ديل_تورتشليب_مودوليس_اكتيفاتيون_هاوس_هولدير_فانيلا_يكسبورت": "deel.torchlip.modules.activation.HouseHolder.vanilla_export",
    "ديل_تورتشليب_مودوليس_اكتيفاتيون_هاوس_هولدير_فوروارد": "deel.torchlip.modules.activation.HouseHolder.forward",
    "ديل_تورتشليب_مودوليس_بولينج_سكاليد_L_2_نورم_بول_2_د": "deel.torchlip.modules.pooling.ScaledL2NormPool2d",
    "ديل_تورتشليب_مودوليس_بولينج_سكاليد_L_2_نورم_بول_2_د_فانيلا_يكسبورت": "deel.torchlip.modules.pooling.ScaledL2NormPool2d.vanilla_export",
    "ديل_تورتشليب_مودوليس_بولينج_سكاليد_L_2_نورم_بول_2_د_فوروارد": "deel.torchlip.modules.pooling.ScaledL2NormPool2d.forward",
    "ديل_تورتشليب_مودوليس_بولينج_سكاليد_ادابتاتيف_L_2_نورم_بول_2_د": "deel.torchlip.modules.pooling.ScaledAdaptativeL2NormPool2d",
    "ديل_تورتشليب_مودوليس_بولينج_سكاليد_ادابتاتيف_L_2_نورم_بول_2_د_فانيلا_يكسبورت": "deel.torchlip.modules.pooling.ScaledAdaptativeL2NormPool2d.vanilla_export",
    "ديل_تورتشليب_مودوليس_بولينج_سكاليد_ادابتاتيف_L_2_نورم_بول_2_د_فوروارد": "deel.torchlip.modules.pooling.ScaledAdaptativeL2NormPool2d.forward",
    "ديل_تورتشليب_مودوليس_بولينج_سكاليد_ادابتيف_افج_بول_2_د": "deel.torchlip.modules.pooling.ScaledAdaptiveAvgPool2d",
    "ديل_تورتشليب_مودوليس_بولينج_سكاليد_ادابتيف_افج_بول_2_د_فانيلا_يكسبورت": "deel.torchlip.modules.pooling.ScaledAdaptiveAvgPool2d.vanilla_export",
    "ديل_تورتشليب_مودوليس_بولينج_سكاليد_ادابتيف_افج_بول_2_د_فوروارد": "deel.torchlip.modules.pooling.ScaledAdaptiveAvgPool2d.forward",
    "ديل_تورتشليب_مودوليس_بولينج_سكاليد_افج_بول_2_د": "deel.torchlip.modules.pooling.ScaledAvgPool2d",
    "ديل_تورتشليب_مودوليس_بولينج_سكاليد_افج_بول_2_د_فانيلا_يكسبورت": "deel.torchlip.modules.pooling.ScaledAvgPool2d.vanilla_export",
    "ديل_تورتشليب_مودوليس_بولينج_سكاليد_افج_بول_2_د_فوروارد": "deel.torchlip.modules.pooling.ScaledAvgPool2d.forward",
    "ديل_تورتشليب_مودوليس_بولينج_كومبوت_بول_سكالينج_عامل": "deel.torchlip.modules.pooling.computePoolScalingFactor",
    "ديل_تورتشليب_مودوليس_دونسامبلينج_ينفيرتيبل_دون_سامبلينج": "deel.torchlip.modules.downsampling.InvertibleDownSampling",
    "ديل_تورتشليب_مودوليس_دونسامبلينج_ينفيرتيبل_دون_سامبلينج_فانيلا_يكسبورت": "deel.torchlip.modules.downsampling.InvertibleDownSampling.vanilla_export",
    "ديل_تورتشليب_مودوليس_ريسيدوال_ليب_ريسيدوال": "deel.torchlip.modules.residual.LipResidual",
    "ديل_تورتشليب_مودوليس_ريسيدوال_ليب_ريسيدوال_فوروارد": "deel.torchlip.modules.residual.LipResidual.forward",
    "ديل_تورتشليب_مودوليس_كونف_سبيكترال_كونف_1_د": "deel.torchlip.modules.conv.SpectralConv1d",
    "ديل_تورتشليب_مودوليس_كونف_سبيكترال_كونف_1_د_فانيلا_يكسبورت": "deel.torchlip.modules.conv.SpectralConv1d.vanilla_export",
    "ديل_تورتشليب_مودوليس_كونف_سبيكترال_كونف_2_د": "deel.torchlip.modules.conv.SpectralConv2d",
    "ديل_تورتشليب_مودوليس_كونف_سبيكترال_كونف_2_د_فانيلا_يكسبورت": "deel.torchlip.modules.conv.SpectralConv2d.vanilla_export",
    "ديل_تورتشليب_مودوليس_كونف_سبيكترال_كونف_بدّل_2_د": "deel.torchlip.modules.conv.SpectralConvTranspose2d",
    "ديل_تورتشليب_مودوليس_كونف_سبيكترال_كونف_بدّل_2_د_فانيلا_يكسبورت": "deel.torchlip.modules.conv.SpectralConvTranspose2d.vanilla_export",
    "ديل_تورتشليب_مودوليس_كونف_فروبينيوس_كونف_2_د": "deel.torchlip.modules.conv.FrobeniusConv2d",
    "ديل_تورتشليب_مودوليس_كونف_فروبينيوس_كونف_2_د_فانيلا_يكسبورت": "deel.torchlip.modules.conv.FrobeniusConv2d.vanilla_export",
    "ديل_تورتشليب_مودوليس_لوس_HKR_لوس": "deel.torchlip.modules.loss.HKRLoss",
    "ديل_تورتشليب_مودوليس_لوس_HKR_لوس_فوروارد": "deel.torchlip.modules.loss.HKRLoss.forward",
    "ديل_تورتشليب_مودوليس_لوس_HKR_مولتيكلاس_لوس": "deel.torchlip.modules.loss.HKRMulticlassLoss",
    "ديل_تورتشليب_مودوليس_لوس_HKR_مولتيكلاس_لوس_فوروارد": "deel.torchlip.modules.loss.HKRMulticlassLoss.forward",
    "ديل_تورتشليب_مودوليس_لوس_KR_لوس": "deel.torchlip.modules.loss.KRLoss",
    "ديل_تورتشليب_مودوليس_لوس_KR_لوس_فوروارد": "deel.torchlip.modules.loss.KRLoss.forward",
    "ديل_تورتشليب_مودوليس_لوس_KR_مولتيكلاس_لوس": "deel.torchlip.modules.loss.KRMulticlassLoss",
    "ديل_تورتشليب_مودوليس_لوس_KR_مولتيكلاس_لوس_فوروارد": "deel.torchlip.modules.loss.KRMulticlassLoss.forward",
    "ديل_تورتشليب_مودوليس_لوس_تاو_BCE_ويث_لوجيتس_لوس": "deel.torchlip.modules.loss.TauBCEWithLogitsLoss",
    "ديل_تورتشليب_مودوليس_لوس_تاو_BCE_ويث_لوجيتس_لوس_فوروارد": "deel.torchlip.modules.loss.TauBCEWithLogitsLoss.forward",
    "ديل_تورتشليب_مودوليس_لوس_تاو_كروس_ينتروبي_لوس": "deel.torchlip.modules.loss.TauCrossEntropyLoss",
    "ديل_تورتشليب_مودوليس_لوس_تاو_كروس_ينتروبي_لوس_فوروارد": "deel.torchlip.modules.loss.TauCrossEntropyLoss.forward",
    "ديل_تورتشليب_مودوليس_لوس_سوفت_HKR_مولتيكلاس_لوس": "deel.torchlip.modules.loss.SoftHKRMulticlassLoss",
    "ديل_تورتشليب_مودوليس_لوس_سوفت_HKR_مولتيكلاس_لوس_سيجنيد_ي_بريد": "deel.torchlip.modules.loss.SoftHKRMulticlassLoss.signed_y_pred",
    "ديل_تورتشليب_مودوليس_لوس_سوفت_HKR_مولتيكلاس_لوس_فوروارد": "deel.torchlip.modules.loss.SoftHKRMulticlassLoss.forward",
    "ديل_تورتشليب_مودوليس_لوس_سوفت_HKR_مولتيكلاس_لوس_قيّد_كورينت_متوسط": "deel.torchlip.modules.loss.SoftHKRMulticlassLoss.clamp_current_mean",
    "ديل_تورتشليب_مودوليس_لوس_سوفت_HKR_مولتيكلاس_لوس_كر_سوفت": "deel.torchlip.modules.loss.SoftHKRMulticlassLoss.kr_soft",
    "ديل_تورتشليب_مودوليس_لوس_سوفت_HKR_مولتيكلاس_لوس_كر_سوفت_بريبروك": "deel.torchlip.modules.loss.SoftHKRMulticlassLoss.kr_soft_preproc",
    "ديل_تورتشليب_مودوليس_لوس_سوفت_HKR_مولتيكلاس_لوس_كومبوت_تيمبيراتور_سوفت_أقصى": "deel.torchlip.modules.loss.SoftHKRMulticlassLoss.computeTemperatureSoftMax",
    "ديل_تورتشليب_مودوليس_لوس_سوفت_HKR_مولتيكلاس_لوس_مولتيكلاس_هينج_بريبروك": "deel.torchlip.modules.loss.SoftHKRMulticlassLoss.multiclass_hinge_preproc",
    "ديل_تورتشليب_مودوليس_لوس_سوفت_HKR_مولتيكلاس_لوس_مولتيكلاس_هينج_سوفت": "deel.torchlip.modules.loss.SoftHKRMulticlassLoss.multiclass_hinge_soft",
    "ديل_تورتشليب_مودوليس_لوس_سوفت_HKR_مولتيكلاس_لوس_مولتيكلاس_هينج_سوفت_بريبروك": "deel.torchlip.modules.loss.SoftHKRMulticlassLoss.multiclass_hinge_soft_preproc",
    "ديل_تورتشليب_مودوليس_لوس_سوفت_HKR_مولتيكلاس_لوس_هكر": "deel.torchlip.modules.loss.SoftHKRMulticlassLoss.hkr",
    "ديل_تورتشليب_مودوليس_لوس_كاتيجوريكال_هينج_لوس": "deel.torchlip.modules.loss.CategoricalHingeLoss",
    "ديل_تورتشليب_مودوليس_لوس_كاتيجوريكال_هينج_لوس_فوروارد": "deel.torchlip.modules.loss.CategoricalHingeLoss.forward",
    "ديل_تورتشليب_مودوليس_لوس_لس_HKR_مولتيكلاس_لوس": "deel.torchlip.modules.loss.LseHKRMulticlassLoss",
    "ديل_تورتشليب_مودوليس_لوس_لس_HKR_مولتيكلاس_لوس_جلب_بوسيتيف": "deel.torchlip.modules.loss.LseHKRMulticlassLoss.get_positive",
    "ديل_تورتشليب_مودوليس_لوس_لس_HKR_مولتيكلاس_لوس_فوروارد": "deel.torchlip.modules.loss.LseHKRMulticlassLoss.forward",
    "ديل_تورتشليب_مودوليس_لوس_لس_HKR_مولتيكلاس_لوس_كومبوت_لس_نيج": "deel.torchlip.modules.loss.LseHKRMulticlassLoss.compute_lse_neg",
    "ديل_تورتشليب_مودوليس_لوس_لس_HKR_مولتيكلاس_لوس_لس_كر": "deel.torchlip.modules.loss.LseHKRMulticlassLoss.lse_kr",
    "ديل_تورتشليب_مودوليس_لوس_لس_HKR_مولتيكلاس_لوس_لس_كر_بريبروك": "deel.torchlip.modules.loss.LseHKRMulticlassLoss.lse_kr_preproc",
    "ديل_تورتشليب_مودوليس_لوس_لس_HKR_مولتيكلاس_لوس_لس_هكر": "deel.torchlip.modules.loss.LseHKRMulticlassLoss.lse_hkr",
    "ديل_تورتشليب_مودوليس_لوس_لس_HKR_مولتيكلاس_لوس_لس_هينج": "deel.torchlip.modules.loss.LseHKRMulticlassLoss.lse_hinge",
    "ديل_تورتشليب_مودوليس_لوس_لس_HKR_مولتيكلاس_لوس_لس_هينج_بريبروك": "deel.torchlip.modules.loss.LseHKRMulticlassLoss.lse_hinge_preproc",
    "ديل_تورتشليب_مودوليس_لوس_نيج_KR_لوس": "deel.torchlip.modules.loss.NegKRLoss",
    "ديل_تورتشليب_مودوليس_لوس_نيج_KR_لوس_فوروارد": "deel.torchlip.modules.loss.NegKRLoss.forward",
    "ديل_تورتشليب_مودوليس_لوس_هينج_مارجين_لوس": "deel.torchlip.modules.loss.HingeMarginLoss",
    "ديل_تورتشليب_مودوليس_لوس_هينج_مارجين_لوس_فوروارد": "deel.torchlip.modules.loss.HingeMarginLoss.forward",
    "ديل_تورتشليب_مودوليس_لوس_هينج_مولتيكلاس_لوس": "deel.torchlip.modules.loss.HingeMulticlassLoss",
    "ديل_تورتشليب_مودوليس_لوس_هينج_مولتيكلاس_لوس_فوروارد": "deel.torchlip.modules.loss.HingeMulticlassLoss.forward",
    "ديل_تورتشليب_مودوليس_لينير_سبيكترال_لينير": "deel.torchlip.modules.linear.SpectralLinear",
    "ديل_تورتشليب_مودوليس_لينير_سبيكترال_لينير_فانيلا_يكسبورت": "deel.torchlip.modules.linear.SpectralLinear.vanilla_export",
    "ديل_تورتشليب_مودوليس_لينير_فروبينيوس_لينير": "deel.torchlip.modules.linear.FrobeniusLinear",
    "ديل_تورتشليب_مودوليس_لينير_فروبينيوس_لينير_فانيلا_يكسبورت": "deel.torchlip.modules.linear.FrobeniusLinear.vanilla_export",
    "ديل_تورتشليب_مودوليس_مودول_سكاليد_ليبستشيتز_مودول": "deel.torchlip.modules.module.ScaledLipschitzModule",
    "ديل_تورتشليب_مودوليس_مودول_سكاليد_ليبستشيتز_مودول_جلب_سكالينج": "deel.torchlip.modules.module.ScaledLipschitzModule.get_scaling",
    "ديل_تورتشليب_مودوليس_مودول_سكاليد_ليبستشيتز_مودول_جلب_سكالينج_عامل": "deel.torchlip.modules.module.ScaledLipschitzModule.get_scaling_factor",
    "ديل_تورتشليب_مودوليس_مودول_سكاليد_ليبستشيتز_مودول_فانيلا_يكسبورت": "deel.torchlip.modules.module.ScaledLipschitzModule.vanilla_export",
    "ديل_تورتشليب_مودوليس_مودول_سيكوينتيال": "deel.torchlip.modules.module.Sequential",
    "ديل_تورتشليب_مودوليس_مودول_سيكوينتيال_فانيلا_يكسبورت": "deel.torchlip.modules.module.Sequential.vanilla_export",
    "ديل_تورتشليب_مودوليس_مودول_شاريد_ليب_فاكتوري": "deel.torchlip.modules.module.SharedLipFactory",
    "ديل_تورتشليب_مودوليس_مودول_شاريد_ليب_فاكتوري_جلب_كورينت_ضرب_قيمة": "deel.torchlip.modules.module.SharedLipFactory.get_current_product_value",
    "ديل_تورتشليب_مودوليس_مودول_شاريد_ليب_فاكتوري_ريجيستير": "deel.torchlip.modules.module.SharedLipFactory.register",
    "ديل_تورتشليب_مودوليس_مودول_فانيلا_موديل": "deel.torchlip.modules.module.vanilla_model",
    "ديل_تورتشليب_مودوليس_مودول_ليبستشيتز_مودول": "deel.torchlip.modules.module.LipschitzModule",
    "ديل_تورتشليب_مودوليس_مودول_ليبستشيتز_مودول_ابلي_ليبستشيتز_عامل": "deel.torchlip.modules.module.LipschitzModule.apply_lipschitz_factor",
    "ديل_تورتشليب_مودوليس_مودول_ليبستشيتز_مودول_جلب_سكالينج": "deel.torchlip.modules.module.LipschitzModule.get_scaling",
    "ديل_تورتشليب_مودوليس_نورماليزاتيون_باتش_سينتيرينج": "deel.torchlip.modules.normalization.BatchCentering",
    "ديل_تورتشليب_مودوليس_نورماليزاتيون_باتش_ليب_نورم": "deel.torchlip.modules.normalization.BatchLipNorm",
    "ديل_تورتشليب_مودوليس_نورماليزاتيون_باتش_ليب_نورم_جلب_سكالينج": "deel.torchlip.modules.normalization.BatchLipNorm.get_scaling",
    "ديل_تورتشليب_مودوليس_نورماليزاتيون_باتش_ليب_نورم_حدّث_رونينج_قيم": "deel.torchlip.modules.normalization.BatchLipNorm.update_running_values",
    "ديل_تورتشليب_مودوليس_نورماليزاتيون_باتش_ليب_نورم_ريسيت_ستاتيس": "deel.torchlip.modules.normalization.BatchLipNorm.reset_states",
    "ديل_تورتشليب_مودوليس_نورماليزاتيون_باتش_ليب_نورم_فانيلا_يكسبورت": "deel.torchlip.modules.normalization.BatchLipNorm.vanilla_export",
    "ديل_تورتشليب_مودوليس_نورماليزاتيون_باتش_ليب_نورم_فوروارد": "deel.torchlip.modules.normalization.BatchLipNorm.forward",
    "ديل_تورتشليب_مودوليس_نورماليزاتيون_سكال_انحياز_لير": "deel.torchlip.modules.normalization.ScaleBiasLayer",
    "ديل_تورتشليب_مودوليس_نورماليزاتيون_سكال_انحياز_لير_فوروارد": "deel.torchlip.modules.normalization.ScaleBiasLayer.forward",
    "ديل_تورتشليب_مودوليس_نورماليزاتيون_لير_سينتيرينج": "deel.torchlip.modules.normalization.LayerCentering",
    "ديل_تورتشليب_مودوليس_نورماليزاتيون_لير_سينتيرينج_فوروارد": "deel.torchlip.modules.normalization.LayerCentering.forward",
    "ديل_تورتشليب_مودوليس_وبسامبلينج_ينفيرتيبل_وب_سامبلينج": "deel.torchlip.modules.upsampling.InvertibleUpSampling",
    "ديل_تورتشليب_مودوليس_وبسامبلينج_ينفيرتيبل_وب_سامبلينج_فانيلا_يكسبورت": "deel.torchlip.modules.upsampling.InvertibleUpSampling.vanilla_export",
    "ديل_تورتشليب_مودوليس_ونكونسترينيد_حشو_كونف_1_د": "deel.torchlip.modules.unconstrained.PadConv1d",
    "ديل_تورتشليب_مودوليس_ونكونسترينيد_حشو_كونف_1_د_فانيلا_يكسبورت": "deel.torchlip.modules.unconstrained.PadConv1d.vanilla_export",
    "ديل_تورتشليب_مودوليس_ونكونسترينيد_حشو_كونف_1_د_فوروارد": "deel.torchlip.modules.unconstrained.PadConv1d.forward",
    "ديل_تورتشليب_مودوليس_ونكونسترينيد_حشو_كونف_2_د": "deel.torchlip.modules.unconstrained.PadConv2d",
    "ديل_تورتشليب_مودوليس_ونكونسترينيد_حشو_كونف_2_د_فانيلا_يكسبورت": "deel.torchlip.modules.unconstrained.PadConv2d.vanilla_export",
    "ديل_تورتشليب_مودوليس_ونكونسترينيد_حشو_كونف_2_د_فوروارد": "deel.torchlip.modules.unconstrained.PadConv2d.forward",
    "ديل_تورتشليب_نورماليزيرس_بجورك_نورماليزاتيون": "deel.torchlip.normalizers.bjorck_normalization",
    "ديل_تورتشليب_نورماليزيرس_سبيكترال_نورماليزاتيون": "deel.torchlip.normalizers.spectral_normalization",
    "ديل_تورتشليب_وتيلس_سقرت_يبس_سقرت_ويث_جراديبس": "deel.torchlip.utils.sqrt_eps.sqrt_with_gradeps",
    "ديل_تورتشليب_وتيلس_سقرت_يبس_سقرت_يبس_جراد": "deel.torchlip.utils.sqrt_eps.SqrtEpsGrad",
    "ديل_تورتشليب_وتيلس_سقرت_يبس_سقرت_يبس_جراد_باكوارد": "deel.torchlip.utils.sqrt_eps.SqrtEpsGrad.backward",
    "ديل_تورتشليب_وتيلس_سقرت_يبس_سقرت_يبس_جراد_فوروارد": "deel.torchlip.utils.sqrt_eps.SqrtEpsGrad.forward",
    "ديل_تورتشليب_ينيت_بجورك": "deel.torchlip.init.bjorck_",
    "ديل_تورتشليب_ينيت_سبيكترال": "deel.torchlip.init.spectral_",
}

DEEL_TORCHLIP_CONSTS = {
    "ديل_تورتشليب_مودوليس_كونف_افتراضي_EPS_بجورك": "deel.torchlip.modules.conv.DEFAULT_EPS_BJORCK",
    "ديل_تورتشليب_مودوليس_كونف_افتراضي_EPS_سبيكترال": "deel.torchlip.modules.conv.DEFAULT_EPS_SPECTRAL",
    "ديل_تورتشليب_مودوليس_لينير_افتراضي_EPS_بجورك": "deel.torchlip.modules.linear.DEFAULT_EPS_BJORCK",
    "ديل_تورتشليب_مودوليس_لينير_افتراضي_EPS_سبيكترال": "deel.torchlip.modules.linear.DEFAULT_EPS_SPECTRAL",
    "ديل_تورتشليب_نورماليزيرس_افتراضي_BETA": "deel.torchlip.normalizers.DEFAULT_BETA",
    "ديل_تورتشليب_نورماليزيرس_افتراضي_BJORK_ديتاتش": "deel.torchlip.normalizers.DEFAULT_BJORK_DETACH",
    "ديل_تورتشليب_نورماليزيرس_افتراضي_EPS_بجورك": "deel.torchlip.normalizers.DEFAULT_EPS_BJORCK",
    "ديل_تورتشليب_نورماليزيرس_افتراضي_EPS_سبيكترال": "deel.torchlip.normalizers.DEFAULT_EPS_SPECTRAL",
    "ديل_تورتشليب_نورماليزيرس_افتراضي_ماكسيتير_بجورك": "deel.torchlip.normalizers.DEFAULT_MAXITER_BJORCK",
    "ديل_تورتشليب_نورماليزيرس_افتراضي_ماكسيتير_سبيكترال": "deel.torchlip.normalizers.DEFAULT_MAXITER_SPECTRAL",
    "ديل_تورتشليب_ينيت_افتراضي_BETA": "deel.torchlip.init.DEFAULT_BETA",
    "ديل_تورتشليب_ينيت_افتراضي_EPS_بجورك": "deel.torchlip.init.DEFAULT_EPS_BJORCK",
    "ديل_تورتشليب_ينيت_افتراضي_EPS_سبيكترال": "deel.torchlip.init.DEFAULT_EPS_SPECTRAL",
    "ديل_تورتشليب_ينيت_افتراضي_ماكسيتير_بجورك": "deel.torchlip.init.DEFAULT_MAXITER_BJORCK",
    "ديل_تورتشليب_ينيت_افتراضي_ماكسيتير_سبيكترال": "deel.torchlip.init.DEFAULT_MAXITER_SPECTRAL",
}

IMPORT_MODULES = ['deel', 'deel.torchlip.functional', 'deel.torchlip.init', 'deel.torchlip.modules.activation', 'deel.torchlip.modules.conv', 'deel.torchlip.modules.downsampling', 'deel.torchlip.modules.linear', 'deel.torchlip.modules.loss', 'deel.torchlip.modules.module', 'deel.torchlip.modules.normalization', 'deel.torchlip.modules.pooling', 'deel.torchlip.modules.residual', 'deel.torchlip.modules.unconstrained', 'deel.torchlip.modules.upsampling', 'deel.torchlip.normalizers', 'deel.torchlip.utils.bjorck_norm', 'deel.torchlip.utils.evaluate_lip_const', 'deel.torchlip.utils.frobenius_norm', 'deel.torchlip.utils.lconv_norm', 'deel.torchlip.utils.sqrt_eps']
IMPORT_CHECK = r"(?<![\w.])(?:deel)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

DEEL_TORCHLIP_HELP = [
    "# deel_torchlip - مكتبة deel للغة APL",
]

_DEEL_TORCHLIP_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _deel_torchlip_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in DEEL_TORCHLIP_CONSTS:
        return DEEL_TORCHLIP_CONSTS[word]
    if word in DEEL_TORCHLIP_FUNCS:
        return DEEL_TORCHLIP_FUNCS[word] + (open_paren or "")
    return match.group(0)


def DEEL_TORCHLIP_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _DEEL_TORCHLIP_TOKEN.sub(_deel_torchlip_replace, text)
