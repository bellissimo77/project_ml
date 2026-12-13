"""Resolve the fixed, checksum-verified Ethereum block dataset."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.request import urlopen

REVISION = "d933c7485c86068c8ef2281f4bbb2c2c43f4dc50"
DATASET = "vnegi10/Ethereum_blockchain_parquet"
SHARDS = (
    ('ethereum__blocks__02640567_to_02765542.parquet', 252228, '5f0a660a209a05fd85ac2ef7e96ebbf4f6a3f6ff01b8270f54037674ec58da2f'),
    ('ethereum__blocks__04140567_to_04265542.parquet', 260670, '7800169d9390524bc3b1ac18a44b2aef9104809bd67d5ec86311740413b3d119'),
    ('ethereum__blocks__04390567_to_04515542.parquet', 260882, '106c82c716c6b0135888bc82e63ede886cc1ae8cc78f87362f2b07930e2d0efb'),
    ('ethereum__blocks__04515567_to_04640542.parquet', 260925, '180b5e51d721f09834e56d44bcf40532b30becd31946fb75b7983512cf95fe5c'),
    ('ethereum__blocks__04640567_to_04765542.parquet', 260391, '6fd825b94f50448155693bf8023607947729743a82ad81ece5084d461cc1fb45'),
    ('ethereum__blocks__04765567_to_04890542.parquet', 259487, 'bc20c0a2eb0678b4148cc210d26e617961af71d00960e8c348aa98c99c67cbd7'),
    ('ethereum__blocks__04890567_to_05015542.parquet', 259718, '743b0f530db7e7d686fccfe6b015c3a73041ae51a494b38cb3812c2da0ee0373'),
    ('ethereum__blocks__05015567_to_05140542.parquet', 260040, 'b9711974a2b3ce89412a4d793e2acf813e65ae78a7dd9103adb85923cf01cbb9'),
    ('ethereum__blocks__05140567_to_05265542.parquet', 260175, '6a37b00be07b86d5a7ca86a7ba2a667cb7785e874ba68b6e4e0181d238d581da'),
    ('ethereum__blocks__05265567_to_05390542.parquet', 261610, '761f6ac8f94cea6240cd67b8e2cd775b691816abca920f1fc22abf71038dc4e5'),
    ('ethereum__blocks__05390567_to_05515542.parquet', 261464, 'a26d4006d42c340886e4bee86e4ea08025ca3e49a425cae71512f859759e0d33'),
    ('ethereum__blocks__05515567_to_05640542.parquet', 260531, 'be38ab059b752e76eb9ea2c3639f97d1ce9010c8e51768f6875a00dfd0821e87'),
    ('ethereum__blocks__05640567_to_05765542.parquet', 259928, '44febcf27b670c06fb3ef18b55fc55913df47a8d18b6a7b9e7b2931439e639d3'),
    ('ethereum__blocks__05765567_to_05890542.parquet', 260656, '5d3000eb2873497b8536e7b4c727a677c61a6296f7e326e0ce23b1645a9eb86a'),
    ('ethereum__blocks__05890567_to_06015542.parquet', 260302, '3f685c47279bf11dc37e5cf379b751a68bfdc9b565f67ae6fa6c54ee2cdda067'),
    ('ethereum__blocks__06015567_to_06140542.parquet', 260733, 'a8a6bcd55c09613d0c0c91426a4ef07afd6f98d8769d843c879e1220cf65f4ec'),
    ('ethereum__blocks__06140567_to_06265542.parquet', 260849, '41b7d761c3197e605ea4d3f7045f8ab3dfe2dc7a87fbd118b4464fc313bfecb7'),
    ('ethereum__blocks__06265567_to_06390542.parquet', 261005, 'b734b9d2497dd6a03d1df1d2fa7550ff4c3b88e4eea454395cb73856ac8fce36'),
    ('ethereum__blocks__06390567_to_06515542.parquet', 262310, 'bec85bca1eae71552268bc3163f9183c047691ae3a08a759886461bf013b0dcf'),
    ('ethereum__blocks__06515567_to_06640542.parquet', 262231, '48f64512924f14c9218ff64be6cbb5ff1034bf01d6e5e2126fff4d96c4e0cdd5'),
    ('ethereum__blocks__06640567_to_06765542.parquet', 261696, 'c3baee30315c0a62731f9f2046f1bed123f7ba03a22a40ce23c9bcf591f4f80f'),
    ('ethereum__blocks__06765567_to_06890542.parquet', 261398, 'b0c9cec0295fc581c64edd351203ff332b19cd6f9f93bfb1a32a53241a8b0185'),
    ('ethereum__blocks__06890567_to_07015542.parquet', 261570, '88c6ac86abdccbfe903cdab46f12b6da4d6a069a589b021e18909dea15e85915'),
    ('ethereum__blocks__07015567_to_07140542.parquet', 262212, '5c8285069f6083225cf37833bff61c139e3a8bd5550dc221d2f87f9533a56f18'),
    ('ethereum__blocks__07140567_to_07265542.parquet', 261793, 'e7b83e3c0c6e11de125868ebbff55c7a1b99e798cee26c90ac0995f201706b2a'),
    ('ethereum__blocks__07265567_to_07390542.parquet', 262273, '9d0e4dd034e372313154e3515d30445d94351729318ebda5f158c7f5f95c6304'),
    ('ethereum__blocks__07390567_to_07515542.parquet', 261361, 'cadb6594719e67b89609e37e784121ae93b40df0cce97c87cdf9f1142ba621aa'),
    ('ethereum__blocks__07515567_to_07640542.parquet', 261993, 'fc729f8885f0f71ea40e85d8e0ad4c6781076fcdf09e4efdb35f73b3246649cb'),
    ('ethereum__blocks__07640567_to_07765542.parquet', 261892, '0a0c23d1438a2f90b7ffb1360c3990eab6fe87bd96dbe258899dd76a30326737'),
    ('ethereum__blocks__07765567_to_07890542.parquet', 260600, 'aebe2db8bf5e384fd082afb6c52961748168a74b93d9008a81700ffefdf5661f'),
    ('ethereum__blocks__07890567_to_08015542.parquet', 262401, '3438de3095d9520eb014dabf1f9afaaba14234e05f9a12c6f97d5bda0c708363'),
    ('ethereum__blocks__08015567_to_08140542.parquet', 263110, '4dc2732a83b1de20d04bd49ef78a770db2be5efa7b9dbef8e06aac1a7ed24e68'),
    ('ethereum__blocks__08140567_to_08265542.parquet', 263692, 'c2860120ec0b2a2ef6c5ef5b93fe93e9491e4796b70338ec30b9d918bc1e8811'),
    ('ethereum__blocks__08265567_to_08390542.parquet', 263294, 'd139275e15e4d0e8e40897e580a85e469293f6fc37748a8fcb4aa0c8f9581ae2'),
    ('ethereum__blocks__08390567_to_08515542.parquet', 262263, '731fc53046e2abe3f3e8452e3a0c3f9db02335307b820da197b86fd5529343f5'),
    ('ethereum__blocks__08515567_to_08640542.parquet', 263248, '2fa57cecfc046d100f260278ac824d3b9be1b1e682499e3ec4dc775d5e1e828f'),
    ('ethereum__blocks__08640567_to_08765542.parquet', 267782, '42d267dae52f17efab944373e2a3c0ed27839c756041712fe3a10f6f44d6fec9'),
    ('ethereum__blocks__08765567_to_08890542.parquet', 267615, '2aaa4003abf44ead9ae955c4facd9130a3b8d3d6ce65028c85f0620ddc7e291d'),
    ('ethereum__blocks__08890567_to_09015542.parquet', 266779, 'a7aadd958bd2762f6eb6313d5cf94e2f1d0f6e9ea7a1e819e0c8be84c115e184'),
    ('ethereum__blocks__09015567_to_09140542.parquet', 266795, 'eb29e723c2bb2fc0ad0bdcd1e9fd5e39b225df696772d9c50760a5c2f8859165'),
    ('ethereum__blocks__09140567_to_09166542.parquet', 59585, '9bb28a160a447fadbd30539c265e46b69dd856da89e1cb636d7397e880fc775d'),
    ('ethereum__blocks__09291567_to_09416542.parquet', 266159, '9ba72a414fb3f426878afa269f93b275e654ab4e465355f4debdb3c30a0b930b'),
    ('ethereum__blocks__09416567_to_09541542.parquet', 265076, '0a7d55019ea3f0f371ce4006113c53ceddb9a239b080b5b394e575c04805bea5'),
    ('ethereum__blocks__09541567_to_09666542.parquet', 265304, '705ac8441e959918087019bcdd355856406d802f8051e585bc383b3e3a5f0376'),
    ('ethereum__blocks__09666567_to_09791542.parquet', 265636, '4a84f7f554d688716891c7c013efcc69e3831d23de017cbd4f3cb5837883d737'),
    ('ethereum__blocks__09791567_to_09916542.parquet', 265085, 'f304963e851d0cbf3a75e316b4cf8b381f529ce0371325d961239b0acb0408b3'),
    ('ethereum__blocks__09916567_to_10041542.parquet', 265249, 'c722f6645ce119bee69c06f3a99cfc6d25caca5a08fc94e92758d270c22a48f1'),
    ('ethereum__blocks__10041567_to_10166542.parquet', 264574, '87902c96b3d4e931e21e9d0f43db3c611d6c70aad30a94b8e8ccfb9da0fad3e9'),
    ('ethereum__blocks__10166567_to_10291542.parquet', 265746, '9e6119939f922eae026e09374dc8985b96497a71fdd139257c203baefcc28b05'),
    ('ethereum__blocks__10291567_to_10416542.parquet', 266938, '2b53e3f3707d3a1294ba163abae5d6ea011d39985ed35dda3d1bbef1405113e7'),
    ('ethereum__blocks__10416567_to_10541542.parquet', 267441, '876784a58a167a3c2f449adc973aaf7ae330241472a90f5e66d80ca0a5f23861'),
    ('ethereum__blocks__10541567_to_10666542.parquet', 266064, '54e07fe1dd5d2e42829fd50711176ac8d566f97b46c3b745a0fff332af848e23'),
    ('ethereum__blocks__10666567_to_10791542.parquet', 265857, '0a9237b557784ae3ff10a8816b28703cf20b4503566e83349ba66d23cfb5cfd3'),
    ('ethereum__blocks__10916567_to_11041542.parquet', 266341, '4afe9b99be255dfa581df9721977f62c7ad1c92dc3b88b66580f57c93edebc12'),
    ('ethereum__blocks__11166567_to_11291542.parquet', 265870, '1ae328d5b7d07bb8f9c1151385b2a82f00f0e23358049109fafb58a26d50fdf8'),
    ('ethereum__blocks__11291567_to_11416542.parquet', 267040, 'b2c79120d31ac7db5f27fffd240dc36233b37971aebe493da933a2520781cda6'),
    ('ethereum__blocks__11416567_to_11541542.parquet', 266741, '4515c5c45796f413b0c529831f69c8dbadc5f8c900c48b08e0f6026c9ce28c69'),
    ('ethereum__blocks__11541567_to_11666542.parquet', 267155, 'cf58532712d153b62d3285215c29be81fda9119beca0fda771544008c767c08c'),
    ('ethereum__blocks__11666567_to_11791542.parquet', 267395, '690220089d367d068faba47c73bd3bf27f12d5f82f03f66bcaaa3acbf798cfa3'),
    ('ethereum__blocks__11791567_to_11916542.parquet', 267365, '2aac7029caa1bbb59e7906cfc154710d3bde90bfa82dadc22ce3a2aaa0f340f6'),
    ('ethereum__blocks__12041567_to_12166542.parquet', 267798, 'adb19058be866ca8d1029b319e3a7f4439fb9741c80fca83aec85e8dc70cabad'),
    ('ethereum__blocks__12166567_to_12291542.parquet', 268924, '055f6544f96f1424fdc0a053dd182c166e58493c71824ce2f2148c3f360bdaf1'),
    ('ethereum__blocks__12416567_to_12541542.parquet', 271021, '5a431fbbe3156c72fec4681198fee935d2e379f7cdf16bd275788edd081e2dd3'),
    ('ethereum__blocks__12541567_to_12666542.parquet', 270271, '412121811aadd7e97f513a895a12e0b8c439f342c757a4852ea3a25c5ebaa7ad'),
    ('ethereum__blocks__12791567_to_12916542.parquet', 269548, '3d4bab37d0250a5e51219277ace5427861524dd24e6955c81903dcac62aa15a0'),
    ('ethereum__blocks__12916567_to_13041542.parquet', 298365, 'c2d727749a8ec5781ec241f8c97521b1af1bd8b555892b7a80771c02af1deed2'),
    ('ethereum__blocks__13041567_to_13166542.parquet', 308832, 'b6a25a99a91ff592ee600ef0ad60f5ead60643844d7dadfdaabbeba463b9fc74'),
    ('ethereum__blocks__13166567_to_13291542.parquet', 308847, '6411e2d249857e52255afb96f20d7f0ed852db2e777020413fca89bb4f8dfd99'),
    ('ethereum__blocks__13291567_to_13416542.parquet', 310646, 'f288881462e5830437372d5eacad9e2820d56137687e13d7623f3586bd39f746'),
    ('ethereum__blocks__13416567_to_13541542.parquet', 310269, 'a5cac4a8a2b2e0a8b1b1cbd33509a444b3f353f785ec962efa3419987d831a54'),
    ('ethereum__blocks__13541567_to_13666542.parquet', 310415, '519fe1f7eb0e85e39bcde83d1c84e00c2d4a0cbd7e586459dfc276e430cd74ed'),
    ('ethereum__blocks__13666567_to_13791542.parquet', 311999, 'fe7a62820c62c8f203970ab66e8f77692fd676ef785288e0e434baddcb519f9a'),
    ('ethereum__blocks__13791567_to_13916542.parquet', 314270, 'c164e6c68e1fab93b6554a313c3df5f0bca3bc42091a915f0753490dfe979cef'),
    ('ethereum__blocks__13916567_to_14041542.parquet', 314646, '54629a68bdae8cef7df8eb3584c0f3225be295d68ea176446ee6c43aeece03af'),
    ('ethereum__blocks__14291567_to_14416542.parquet', 313910, '2baa76c82fc725e25bdabae6c08029c25491c3543ccce2562af25da4f80ade22'),
    ('ethereum__blocks__14416567_to_14541542.parquet', 313614, 'd1f09b11c3545dbf10e28930a51004468ceff6894e4806602b92d20e508b0698'),
    ('ethereum__blocks__14541567_to_14666542.parquet', 313396, '05c3768725ca28672eaccc371d09e5518178d04e81aedb97fdf8f2510fe6a7f0'),
    ('ethereum__blocks__14666567_to_14791542.parquet', 314302, '0b3bc957f165693958f4185197d320130df085a0c4193b5b17990263d2b82495'),
    ('ethereum__blocks__14791567_to_14916542.parquet', 313202, 'f1febf6ed8b4e61da77aa729fbbef10d65ade7c6c32ea7f206e65b01452671ff'),
    ('ethereum__blocks__14916567_to_15041542.parquet', 313954, 'c528c452c139c838107620cfc6011db223d8a06e545d4b00a7baafb9e5882074'),
    ('ethereum__blocks__15041567_to_15166542.parquet', 312745, '1f85cf0402b760e0fa982f418be650fa49b06e2b30678e40b31c3e4c3fead561'),
    ('ethereum__blocks__15166567_to_15291542.parquet', 312683, 'e6dbbe233ae31bae4a073b3cc9794c97db614a83c9cfbef482591d4bae0c4ceb'),
    ('ethereum__blocks__15291567_to_15416542.parquet', 312308, '9be3c32dd7aa6e28dd4e72ce8863fa6581b1b83fac3bafcc0857ee865469cafd'),
    ('ethereum__blocks__15416567_to_15541542.parquet', 312972, '7e0c7b6a95a5c22e59bbe3238a943208d1feacffbba3e5d26ff6ab4f8463ccd8'),
    ('ethereum__blocks__15541567_to_15666542.parquet', 301688, '5fe46eed50a9784c83355fea60cd4bba86773d0f51007f56bfbea2a9d8d1a1fc'),
    ('ethereum__blocks__15791567_to_15916542.parquet', 302486, 'b2a59a9ce98512ace9d97025d87ca850abeb4a02a97ff88eb70ba7557e3f7068'),
    ('ethereum__blocks__15916567_to_16041542.parquet', 301334, 'af95aa3bfcd047eeb2b4d09b5a3273efd78c7b020f5c70d3730668f6a764fdf2'),
    ('ethereum__blocks__16166567_to_16291542.parquet', 301648, 'b9ef0e43f5b4ac50b5cdcb038694ccb19811d9a9dc02629a5884108c55e70b5d'),
    ('ethereum__blocks__16291567_to_16416542.parquet', 302336, '3c990c255e44d74a04e4b79d6ffaac00091efaf894349d148e7084edc6c57de8'),
    ('ethereum__blocks__16541567_to_16666542.parquet', 303016, '5c0bce8c2d3afe0c436f638563d3e9deddc6a88fdb6221d9f43ac3bdcb56a318'),
    ('ethereum__blocks__16791567_to_16916542.parquet', 302424, '2125378f5b86c9c0018dd5b1ab4643351dff8c1370f6505c2be3d40e340e06cc'),
    ('ethereum__blocks__16916567_to_17041542.parquet', 304827, '59cb4e946bae364914862db4a3ac4ba9dc8a26b6dad3c2c590f5badaeae05f49'),
    ('ethereum__blocks__17041567_to_17166542.parquet', 305962, '33dee9332109546be67e7143271ac153deea425fb6fa7dd81c5979b283fe8cc9'),
    ('ethereum__blocks__17166567_to_17291542.parquet', 306099, '39d1238ef2e14dade1bea67e36c3fff44f12b034d5f3d37f18e9b01308c7094b'),
    ('ethereum__blocks__17291567_to_17416542.parquet', 305055, 'f61b12ab954bf1c4ace2c7d263dd129d1b459f94d334602690ed3714225b1401'),
    ('ethereum__blocks__17416567_to_17541542.parquet', 303560, 'd26a519146ecf41450f608a3da8280bde78f1bcdbbd94b7f682c678c920d671e'),
    ('ethereum__blocks__17791567_to_17916542.parquet', 302795, 'c5f70e27492083a7305d255acd56cb6e2b58e15673f9dc53b37e45dca5f388d4'),
    ('ethereum__blocks__17916567_to_18041542.parquet', 304206, '6a618c1eb11b9e2750d5e8af39ca86234657cc488f619c840e87fec4ecfa89d8'),
    ('ethereum__blocks__18041567_to_18166542.parquet', 302860, '7d41b293208bb9872072cf6b1472f27c93455d7ab0c427eacb821004e6e423eb'),
    ('ethereum__blocks__18291567_to_18416542.parquet', 298921, '50269312246b6b2ab1ddda261e83545f6e71cc2e4eb73db29b7e435abfc5db19'),
    ('ethereum__blocks__18416567_to_18541542.parquet', 303647, '3bcc1aadbaf76f078c4d3a00ba0935e4d744e9bfd214e7e3da0c8fabd333fe07'),
    ('ethereum__blocks__18541567_to_18666542.parquet', 303520, '95cfb8ffe7cd1aed9376169a00b1e44a130f14b05b7e83eef45a44e455d0cad3'),
    ('ethereum__blocks__18666567_to_18791542.parquet', 305837, '59fa67aa4e5612605c8671e552b775affb268ffba72d3994ad53a9371f0edd97'),
    ('ethereum__blocks__18791567_to_18916542.parquet', 304798, '57e1917d7692e1f6cce6e9e1a47118f4a060d9524229cc323a0b1643ed827e8e'),
    ('ethereum__blocks__19041567_to_19166542.parquet', 300216, '07bf0f2248b9b851e73f1c9b8ba8cd8b1c4f567e93ac37454c120254b5cb1882'),
    ('ethereum__blocks__19166567_to_19291542.parquet', 302059, '2a7b82db30fcc108af3ff7f98d02bbc891221f75658b6904f72b6342e6f4fb75'),
    ('ethereum__blocks__19291567_to_19416542.parquet', 303016, '894f1a1d82306e352a91e867523a83b4c4474ae5331429ecd85c38e53895e5ec'),
    ('ethereum__blocks__19416567_to_19541542.parquet', 304208, '4b2b4b3ada218482e9d2183df5b6ce198d6220473ba8932c1484e2f7398f2cb6'),
    ('ethereum__blocks__19666567_to_19791542.parquet', 298269, 'cca0c1cc0726a09a03469a8301b9cd6751f839c7f8c000f738183c478f2c665c'),
    ('ethereum__blocks__19791567_to_19916542.parquet', 296811, '5be7ea77ab0e0fb4820d56b611761bc79719ba8954076fc37591a86ce13bbdeb'),
    ('ethereum__blocks__19916567_to_20041542.parquet', 296738, 'fdd108acfb723220c8869f19b83e6fc740ec5720fd12baea9b8035316b3735ff'),
    ('ethereum__blocks__20041567_to_20166542.parquet', 296680, '82e30c2212f5c249966331510ef1da20d1e2a5f224d4e1e809714662342005c1'),
    ('ethereum__blocks__20166567_to_20291542.parquet', 297304, '9113789013b3c3ad0cc3f3d901a9d117b20c8212cc5082bdee238fe4dee59e80'),
    ('ethereum__blocks__20291567_to_20416542.parquet', 296840, '792f9ca1ca36298d5f9fc87057f6d56d22a3d641caa10edec9e138004eead371'),
    ('ethereum__blocks__20416567_to_20541542.parquet', 296321, '3a6a9deef469e5998958a19af145617553929e1027dabc12c0adb88e146e2d23'),
    ('ethereum__blocks__20541567_to_20666542.parquet', 295977, '9c93e16cbbb2356c441e7330ccb1797afe934731b8c4b9b2b03b1e6752527dd7'),
    ('ethereum__blocks__20666567_to_20791542.parquet', 296569, '2552cee41ce2c3be25826bdde8b12b79e3c156db27f84e6cfd148b0aa3d28a3c'),
    ('ethereum__blocks__20791567_to_20916542.parquet', 296617, '31b30e119bfb87d8eb16e0fec0222d33046e41909e9a86c54e3cacc596cba765'),
    ('ethereum__blocks__20916567_to_21041542.parquet', 297012, '4bb678ddf905f3417a91dfb164f248bff894e4a3cb450e48099cb3108021bec0'),
    ('ethereum__blocks__21041567_to_21166542.parquet', 296255, 'a96f5ae9170700329bfec2fc5d3e1ca335068fb634e4196e60ad79fe5d32eb80'),
    ('ethereum__blocks__21166567_to_21291542.parquet', 297133, '97c8e4c9e12909062757767a2168bfa3643b860f02aaf453fa0e43dbabe6c01b'),
    ('ethereum__blocks__21291567_to_21416542.parquet', 297449, '738715c63cd6b919bd9a3b76fe5c6352834d9076fa1b0d53e91a8bd9a32b43cc'),
    ('ethereum__blocks__21416567_to_21541542.parquet', 296729, 'dfa4b14f4ce4b191204882f170e110dd99d199725a15f1872e16fd4cc448cd2c'),
    ('ethereum__blocks__21541567_to_21666542.parquet', 296915, 'b57ffefbd2e0176804100460aa9933f3351bbc2eda9813659e27a43908216c5d'),
    ('ethereum__blocks__21666567_to_21791542.parquet', 296148, '0d358144aa4592d726e3cd570fb868d05d47e188056cd7bdc67f0d4b17b499ac'),
    ('ethereum__blocks__21791567_to_21916542.parquet', 295839, '73fd167e63b484c90ae2d2836ba4a8d89a604a3d416797d37ee3f13bbf7ea55b'),
    ('ethereum__blocks__21916567_to_22041542.parquet', 295940, '03d123958c0e2d06561b8680c09809e9fb324e81c7df2179a42883b6affe58e8'),
    ('ethereum__blocks__22041567_to_22126542.parquet', 202004, 'ed0c11dc1e7ff7c862e0bb632d6f40608385d462d87b82bf7c071f0914dc6609'),
    ('ethereum__blocks__22126567_to_22251542.parquet', 295068, 'fe7c151db63a01e4c538c230ca69cb888d4accbf57ff4a8422df5c8f503396e3'),
    ('ethereum__blocks__22501567_to_22626542.parquet', 295497, 'f6572c7e305625989e5f52a76b1a167cd21039eee58eb9bb60d5306ce7d43b0b'),
    ('ethereum__blocks__22876567_to_23001542.parquet', 294942, '1778a64842745f201c664334bf790df3d39fbc34e663a237144e46e9d9616642'),
    ('ethereum__blocks__23876567_to_24001542.parquet', 294022, '7cd2bc4c1adb3396373d6334a3d33589b6f0c7553333ae0c53b8b65576bb363d'),
)


def matches_manifest(path, size, expected_hash):
    return (
        path.is_file()
        and path.stat().st_size == size
        and sha256(path.read_bytes()).hexdigest() == expected_hash
    )


def fetch_shard(shard, directory):
    name, size, expected_hash = shard
    path = directory / name
    if matches_manifest(path, size, expected_hash):
        return path

    url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/blocks/{name}"
    for attempt in range(3):
        try:
            with urlopen(url, timeout=60) as response:
                data = response.read()
            if len(data) != size or sha256(data).hexdigest() != expected_hash:
                raise ValueError(f"Checksum mismatch: {name}")
            break
        except (OSError, ValueError):
            if attempt == 2:
                raise
            sleep(2 ** attempt)

    temporary_path = None
    try:
        with NamedTemporaryFile(dir=directory, suffix=".part", delete=False) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(data)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return path


def find_data():
    configured = os.environ.get("ETH_BLOCKS")
    if configured:
        directory = Path(configured).expanduser()
        files = []
        for name, size, expected_hash in SHARDS:
            path = directory / name
            if not matches_manifest(path, size, expected_hash):
                raise ValueError(f"Missing file or checksum mismatch in ETH_BLOCKS: {path}")
            files.append(path)
        return files

    directory = Path("ethereum_data/blocks")
    directory.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        return list(pool.map(lambda shard: fetch_shard(shard, directory), SHARDS))
