locals {
  project = "project-e00jmtwppr004dzaxy7qek" # alumni-grants (shared: only touch sairamesh-cpt-*)
  subnet  = "vpcsubnet-e00zgz3cm9t6wddqz6"
}

resource "nebius_compute_v1_disk" "boot" {
  parent_id           = local.project
  name                = "sairamesh-cpt-boot"
  type                = "NETWORK_SSD"
  block_size_bytes    = 4096
  size_bytes          = 1024 * 1024 * 1024 * var.boot_disk_size_gb
  source_image_family = { image_family = "ubuntu24.04-cuda13.0" }
}

# Our own firewall group (the project's default one is shared): SSH in, everything out.
resource "nebius_vpc_v1_security_group" "ssh" {
  parent_id  = local.project
  name       = "sairamesh-cpt-ssh"
  network_id = "vpcnetwork-e00gwhyhppa8kxe1tm" # default-network of alumni-grants
}
resource "nebius_vpc_v1_security_rule" "ssh_in" {
  parent_id = nebius_vpc_v1_security_group.ssh.id
  name      = "sairamesh-cpt-ssh-in"
  access    = "ALLOW"
  protocol  = "TCP"
  ingress   = { destination_ports = [22] }
}
resource "nebius_vpc_v1_security_rule" "all_out" {
  parent_id = nebius_vpc_v1_security_group.ssh.id
  name      = "sairamesh-cpt-all-out"
  access    = "ALLOW"
  protocol  = "ANY"
  egress    = {}
}

# Which machine uses the disk: "loader" (small CPU machine: downloads + builds the library before
# the window) or "h100" (from Dec 1 00:00 UK). Switching deletes one machine and creates the other;
# the disk is a separate resource, so it and everything on it stay.
variable "machine" {
  type    = string
  default = "loader"
  validation {
    condition     = contains(["loader", "h100", "none"], var.machine)
    error_message = "machine must be loader, h100 or none"
  }
}

locals {
  network = [{
    name            = "eth0", subnet_id = local.subnet, ip_address = {}, public_ip_address = {},
    security_groups = [{ id = nebius_vpc_v1_security_group.ssh.id }]
  }]
  cloud_init = <<-EOT
    #cloud-config
    users:
      - name: ubuntu
        sudo: 'ALL=(ALL) NOPASSWD:ALL'
        shell: /bin/bash
        ssh_authorized_keys:
          - ${trimspace(file("~/.ssh/nebius_key.pub"))}
  EOT
}

# No GPU, so no GPU reservation to use: the STRICT rule is for the reserved H100s.
resource "nebius_compute_v1_instance" "loader" {
  count     = var.machine == "loader" ? 1 : 0
  parent_id = local.project
  name      = "sairamesh-cpt-loader"
  # 4 cores: the tenant allows 24 non-GPU cores in all, and 20 are used by others
  resources            = { platform = "cpu-d3", preset = "4vcpu-16gb" }
  boot_disk            = { attach_mode = "READ_WRITE", existing_disk = nebius_compute_v1_disk.boot }
  network_interfaces   = local.network
  cloud_init_user_data = local.cloud_init
}

resource "nebius_compute_v1_instance" "h100" {
  count     = var.machine == "h100" ? 1 : 0
  parent_id = local.project
  name      = "sairamesh-cpt-h100"
  resources = { platform = "gpu-h100-sxm", preset = "8gpu-128vcpu-1600gb" }

  # Organiser's rule: STRICT = only the reserved GPUs, or fail. Never AUTO (it falls back to
  # pay-as-you-go) - hard-coded on purpose, not a variable.
  reservation_policy = { policy = "STRICT" }

  boot_disk            = { attach_mode = "READ_WRITE", existing_disk = nebius_compute_v1_disk.boot }
  network_interfaces   = local.network
  cloud_init_user_data = local.cloud_init
}

output "ip" {
  value = one(concat(nebius_compute_v1_instance.loader, nebius_compute_v1_instance.h100)[*].status.network_interfaces[0].public_ip_address.address)
}
