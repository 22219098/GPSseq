import voxelmorph as vxm


def build_model():
    model = vxm.networks.VxmDense(
        (256, 256), [[32, 32, 32, 32], [32, 32, 32, 32, 32, 16]],
        int_steps=0)
    model.compile(optimizer='Adam',
                  loss=[vxm.losses.MSE().loss, vxm.losses.Grad('l2').loss],
                  loss_weights=[1, 0.05])
    return model
