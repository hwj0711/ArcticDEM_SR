import torch.optim as optim
import random
from data import *
from Model.tfasr_model import Generator as tfasr
from Model.MDBN_new import MDBN as MDBN_hou
from Model.MDBN_qianup import MDBN as MDBN_qian
from Model.StfeT import Generator as StfeT
from Model.EDSR import EDSR
from Model.network_swinir import SwinIR
from Model.SRFormer import SRFormer
from Model.ESRGAN import ESRGAN
from Model.IPG_arch import IPG
from Model.dat_arch import DAT
from Model.CTASRNet import CTASRNet
from Model.network_gsdem import GSDEM
from DEM_features import Slope_net

import copy
from torch.utils.data import DataLoader
from DBM_features import *
import math

#############
model_name="GSDEM"#"TfaSR":"StfeT":"MDBN_qian":"MDBN_hou":
batchsize = 32#"TfaSR":16,"StfeT":62,"MDBN_qian"24:,"MDBN_hou":128:,
# "EDSR":128,"SwinIR":42,"SRFormer":32"ESRGAN":20"IPG":4"DAT"28
model_name1= model_name
logfilpath ='./Logs/'+model_name1+'_rmse.txt'
logfilpath_test = './Logs_test/'+model_name1+'_eval_rmse.txt'
pthpath ='./Checkpoints/'+model_name1+'/'  #'./Checkpoints/StfeT/StfeT_%d.pth' % (epoch))
###############

try:
    os.makedirs(pthpath)
except OSError:
    pass

seed = 10
torch.manual_seed(seed)  # 为CPU设置随机种子
torch.cuda.manual_seed(seed)  # 为当前GPU设置随机种子
torch.cuda.manual_seed_all(seed)  # 为所有GPU设置随机种子
random.seed(seed)
np.random.seed(seed)

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
epochs = 100
lr = 1e-4
upscale = 4
height = 56
width = 56
slope_weight = 0
cutdepth_weight = 0
#multerrain
# trainlr_folders = [r'./dataset_new/60s/train', r'./dataset_new/60s_terrain/slope/train']
# trainhr_folder = r'./dataset_new/15s/train'
#
# vallr_folders = [r'./dataset_new/60s/val', r'./dataset_new/60s_terrain/slope/val']
# valhr_folder = r'./dataset_new/15s/val'

#singleterrain
trainlr_folders = [r'D:/Learning/Code_test/北冰洋中脊/train224-56/LR']
trainhr_folder = r'D:/Learning/Code_test/北冰洋中脊/train224-56/HR'

vallr_folders = [r'D:/Learning/Code_test/北冰洋中脊/test224-56/LR']
valhr_folder = r'D:/Learning/Code_test/北冰洋中脊/test224-56/HR'

traindataset = Dataset(trainlr_folders, trainhr_folder, lr_transform=lr_transform)
valdataset = Dataset(vallr_folders, valhr_folder, lr_transform=lr_transform)

traindata_loader = DataLoader(traindataset, batch_size=batchsize, shuffle=False, drop_last=True)
valdata_loader = DataLoader(valdataset, batch_size=1)
#
if model_name == "TfaSR":
    model = tfasr(16, upscale).to(device)
elif model_name == "StfeT":
    model = StfeT(16, upscale).to(device)
elif model_name == "MDBN_qian":
    model = MDBN_qian().to(device)
elif model_name == "MDBN_hou":
    model = MDBN_hou().to(device)
elif model_name == "EDSR":
    model = EDSR().to(device)
elif model_name == "SwinIR":
    model = SwinIR(upscale=4, img_size=(height, width),
                   window_size= 7, img_range=1., depths=[6, 6, 6, 6],
                   embed_dim=60, num_heads=[6, 6, 6, 6], mlp_ratio=2, upsampler='pixelshuffledirect').to(device)
elif model_name == "SRFormer":
    model = SRFormer(upscale=4,
                     in_chans=1,
                     img_size=64,
                     window_size=16,
                     img_range=1.,
                     depths=[6, 6, 6, 6],
                     embed_dim=60,
                     num_heads=[6, 6, 6, 6],
                     mlp_ratio=2,
                     upsampler='pixelshuffledirect',
                     resi_connection='1conv').to(device)
elif model_name == "ESRGAN":
    model = ESRGAN(1, 1, 64, 23, gc=32, upscale=4, norm_type=None, act_type='leakyrelu', \
                mode='CNA', res_scale=1, upsample_mode='upconv').to(device)
elif model_name == "IPG":
    model = IPG(
        upscale=4,
        in_chans=3,
        img_size=(height, width),
        window_size=16,
        img_range=1.,
        depths=[6, 6, 6, 6, 6, 6],
        embed_dim=180,
        num_heads=[6, 6, 6, 6, 6, 6],
        mlp_ratio=4,
        upsampler='pixelshuffle',
        resi_connection='1conv',
        graph_flags=[1, 1, 1, 1, 1, 1],
        stage_spec=[['GN', 'GS', 'GN', 'GS', 'GN', 'GS'], ['GN', 'GS', 'GN', 'GS', 'GN', 'GS'],
                    ['GN', 'GS', 'GN', 'GS', 'GN', 'GS'], ['GN', 'GS', 'GN', 'GS', 'GN', 'GS'],
                    ['GN', 'GS', 'GN', 'GS', 'GN', 'GS'], ['GN', 'GS', 'GN', 'GS', 'GN', 'GS']],
        dist_type='cossim',
        top_k=256,
        head_wise=0,
        sample_size=32,
        graph_switch=1,
        flex_type='interdiff_plain',
        FFNtype='basic-dwconv3',
        conv_scale=0,
        conv_type='dwconv3-gelu-conv1-ca',
        diff_scales=[10, 1.5, 1.5, 1.5, 1.5, 1.5],
        fast_graph=1
    ).to(device)
elif model_name == "DAT":
    model = DAT(
        upscale=4,
        in_chans=1,
        img_size=56, #64,
        img_range=1.,
        depth=[18],
        embed_dim=60,
        num_heads=[6],
        expansion_factor=2,
        resi_connection='3conv',
        split_size=[7,28], #[8, 32],
        upsampler='pixelshuffledirect',
    ).to(device)

elif model_name == "CTASRNet":
    model = CTASRNet(scale=4, in_ch=1, dim=64, n_tafab=8,
                     win_size=8, num_heads=4, n_dirs=8).to(device)

elif model_name == "GSDEM":
    model = GSDEM(upscale=4, img_size=(height, width),
                  window_size=8, img_range=1., depths=[6, 6, 6, 6],
                  embed_dim=60, num_heads=[6, 6, 6, 6], mlp_ratio=2, upsampler='pixelshuffledirect').to(device)

content_criterion = nn.L1Loss().to(device)
mse_criterion = nn.MSELoss().to(device)
optimiser = optim.Adam(model.parameters(), lr=lr)


print(device)
if torch.cuda.device_count() > 1:
    print("You have", torch.cuda.device_count(), "GPUs!")
    model = nn.DataParallel(model)
model.to(device)

best_weights = copy.deepcopy(model.state_dict())
best_epoch = 0
best_rmse = float('inf')

for epoch in range(1, epochs + 1):
    mean_dbm_loss = 0.0
    mean_generator_content_loss = 0.0
    mean_generator_slope_loss = 0.0
    mean_generator_cutdepth_loss = 0.0
    mean_generator_total_loss = 0.0
    model.train()
    mm=1
    for lr_images, hr_image, up_image, lr_min_vals, lr_max_vals in traindata_loader:
        # lr_dbm, lr_BPI = torch.split(lr_images, 1, dim=1)
        lr_dbm = lr_images.to(device)
        up_dbm = up_image.to(device)
        if model_name == "TfaSR" or model_name == "MDBN_qian" :
            srdbm = model(up_dbm)
        elif (model_name == "StfeT" or model_name == "MDBN_hou" or model_name == "ESRGAN"
              or model_name == "EDSR" or model_name == "SwinIR" or model_name == "SRFormer"
              or model_name == "IPG" or model_name == "DAT" or model_name == "CTASRNet" or model_name == "GSDEM"):
            srdbm = model(lr_dbm)

        hrdbm = hr_image.to(device)

        optimiser.zero_grad()
        loss_depth = content_criterion(srdbm, hrdbm)

        high_slope = Slope_net(hrdbm)
        fake_slope = Slope_net(srdbm)
        generator_slope_loss = content_criterion(high_slope, fake_slope)

        shaded_real = hillshade(hrdbm)
        shaded_fake = hillshade(srdbm)
        generator_shaded_loss = content_criterion(shaded_real, shaded_fake)

        #total loss
        loss_total = loss_depth + generator_shaded_loss
        loss_total.backward()
        optimiser.step()

        dbm_loss = 0
        for j in range(batchsize):
            hr_normalize = min_max_denormalize(hrdbm[j], lr_min_vals[j], lr_max_vals[j])
            sr_normalize = min_max_denormalize(srdbm[j], lr_min_vals[j], lr_max_vals[j])
            dbm_loss += math.sqrt(mse_criterion(hr_normalize, sr_normalize))
        dbm_loss = dbm_loss / batchsize
        print(
            '\r[%d/%d]/[%d/%d] Generator_Loss (Content/dbmloss): %.8f;%8f' % (
                epoch, epochs,mm,len(traindata_loader),
                loss_depth,
                dbm_loss))
        mm=mm+1

        mean_generator_total_loss += loss_total
        mean_dbm_loss += dbm_loss
    mean_generator_total_loss = mean_generator_total_loss / len(traindataset)
    mean_dbm_loss = mean_dbm_loss / len(traindataset) * batchsize
    train_ave_errlog = open(logfilpath_test, 'a')
    train_ave_errlog.write(
        '\r[%d/%d] Generator_Loss (MeanContent/Meandbmloss): %.8f;%8f\n' % (
            epoch, epochs,
            mean_generator_total_loss,
            mean_dbm_loss))
    train_ave_errlog.close()
    print(
        '\r[%d/%d] Generator_Loss (MeanContent/Meandbmloss): %.8f;%8f\n' % (
            epoch, epochs,
            mean_generator_total_loss,
            mean_dbm_loss))

    model.eval()
    eval_rmse = 0
    with (torch.no_grad()):
        mean_dbm_loss2 = 0.0
        for vallr_images, valhr_image, valup_image, vallrmin, vallrmax in valdata_loader:
            vallr_dbm = vallr_images.to(device)
            valup_dbm = valup_image.to(device)
            # vallr_dbm, vallr_BPI = torch.split(vallr_images, 1, dim=1)
            if model_name == "TfaSR" or model_name == "MDBN_qian":
                valsrdbm = model(valup_dbm)
            elif model_name == "StfeT" or model_name == "MDBN_hou" or model_name == "EDSR" or \
                model_name == "SwinIR" or model_name == "SRFormer" or model_name == "ESRGAN" or\
                model_name == "IPG" or model_name == "DAT" or model_name == "CTASRNet"or model_name == "GSDEM":
                valsrdbm = model(vallr_dbm)

            valhrdbm = valhr_image.to(device)
            vallrmin, vallrmax = vallrmin.to(device), vallrmax.to(device)

            valhr_normalize = min_max_denormalize(valhrdbm, vallrmin, vallrmax)
            valsr_normalize = min_max_denormalize(valsrdbm, vallrmin, vallrmax)
            eval_rmse += math.sqrt(mse_criterion(valhr_normalize, valsr_normalize))

        eval_rmse = eval_rmse/len(valdataset)
        eval_ave_errlog = open(logfilpath, 'a')
        eval_ave_errlog.write(
            '\r[%d/%d] eval_RMSE: %.4f' % (
                epoch, epochs, eval_rmse))
        eval_ave_errlog.close()
        print('Epoch: [%d/%d], eval_rmse: %.4f' % (epoch, epochs, eval_rmse))
    if epoch!=0 and epoch % 25 == 0:
        # Do checkpointing
        torch.save(model.state_dict(), pthpath+'%d.pth' % (epoch))

    if eval_rmse < best_rmse:
        best_epoch = epoch
        best_rmse = eval_rmse
        best_weights = copy.deepcopy(model.state_dict())
    print('best epoch: {}, rmse: {:.4f}'.format(best_epoch, best_rmse))
    torch.save(best_weights, pthpath + 'best.pth')

